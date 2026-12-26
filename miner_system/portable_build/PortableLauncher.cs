using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Runtime.InteropServices;

class Program
{
    static Process server = null;
    static string root = "";
    static bool noBrowser = false;
    static bool stopping = false;
    static readonly object gate = new object();
    // Windows job object: child server dies when this console process goes away.
    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_BASIC_LIMIT_INFORMATION
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct IO_COUNTERS
    {
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, IntPtr lpInfo, uint cbInfo);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr hObject);
    static IntPtr killOnCloseJob = IntPtr.Zero;

    static bool AttachToKillOnCloseJob(Process proc)
    {
        IntPtr job = IntPtr.Zero;
        IntPtr ptr = IntPtr.Zero;
        try
        {
            job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) return false;
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            ptr = Marshal.AllocHGlobal(size);
            Marshal.StructureToPtr(info, ptr, false);
            if (!SetInformationJobObject(job, 9, ptr, (uint)size)) { CloseHandle(job); return false; }
            if (!AssignProcessToJobObject(job, proc.Handle)) { CloseHandle(job); return false; }
            killOnCloseJob = job; // keep the handle open for the launcher lifetime
            return true;
        }
        catch { if (job != IntPtr.Zero) CloseHandle(job); return false; }
        finally { if (ptr != IntPtr.Zero) Marshal.FreeHGlobal(ptr); }
    }


    static void Say(string s) { Console.WriteLine(s); }
    static void Err(string s) { Console.Error.WriteLine(s); }

    static string Excerpt(string s, int n)
    {
        if (s == null) return "";
        s = s.Replace("\n", " ").Replace("\r", " ").Trim();
        if (s.Length > n) s = s.Substring(0, n) + "...";
        return s;
    }

    static bool TryGet(string url, int timeoutMs, out string body)
    {
        body = "";
        try
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
            req.Method = "GET";
            req.Proxy = null;
            req.Timeout = timeoutMs;
            req.ReadWriteTimeout = timeoutMs;
            req.KeepAlive = false;
            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            {
                using (Stream st = resp.GetResponseStream())
                using (StreamReader sr = new StreamReader(st, Encoding.UTF8))
                    body = sr.ReadToEnd();
                return (int)resp.StatusCode == 200;
            }
        }
        catch (WebException we)
        {
            try
            {
                if (we.Response != null)
                {
                    using (Stream st = we.Response.GetResponseStream())
                    using (StreamReader sr = new StreamReader(st, Encoding.UTF8))
                        body = sr.ReadToEnd();
                }
            }
            catch { }
            if (string.IsNullOrEmpty(body)) body = we.Message;
            return false;
        }
        catch (Exception e) { body = e.Message; return false; }
    }

    static int FreeLoopbackPort()
    {
        TcpListener l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int p = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return p;
    }

    static bool PortAvailable(int p)
    {
        try { TcpListener l = new TcpListener(IPAddress.Loopback, p); l.Start(); l.Stop(); return true; }
        catch { return false; }
    }

    static void ShutdownServer()
    {
        lock (gate)
        {
            if (stopping) return;
            stopping = true;
            try
            {
                if (server != null && !server.HasExited)
                {
                    server.Kill();
                    server.WaitForExit(5000);
                }
            }
            catch { }
        }
    }

    static int Fail(string msg)
    {
        Err(msg);
        Console.WriteLine();
        if (!noBrowser)
        {
            Console.WriteLine("按回车键关闭窗口...");
            try { Console.ReadLine(); } catch { }
        }
        return 1;
    }

    static void Usage()
    {
        Say("矿工姿态与行为识别 · 便携版启动器");
        Say("用法: 启动软件.exe [--no-browser] [--port 8765]");
        Say("  默认自动选择空闲端口并打开浏览器；请保持本窗口打开，关闭窗口即可停止服务。");
        Say("  --no-browser  只启动本地服务，不自动打开浏览器");
        Say("  --port N      指定监听端口（仅本机 127.0.0.1）");
    }

    static int Main(string[] args)
    {
        try { Console.OutputEncoding = new UTF8Encoding(false); } catch { }
        try { Console.Title = "矿工姿态与行为识别 · 便携版（请保持本窗口开启）"; } catch { }
        root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        int chosenPort = -1;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--help" || args[i] == "-h" || args[i] == "/?") { Usage(); return 0; }
            else if (args[i] == "--no-browser") noBrowser = true;
            else if (args[i] == "--port")
            {
                if (i + 1 >= args.Length || !int.TryParse(args[i + 1], out chosenPort) || chosenPort < 1 || chosenPort > 65535)
                    return Fail("端口参数无效。请使用 1 到 65535 之间的数字。");
                i++;
            }
            else { Err("未知参数: " + args[i]); Usage(); return 2; }
        }

        Say("矿工姿态与行为识别 · 便携版 v2.0.0");
        Say("解压目录: " + root);
        if (IntPtr.Size != 8) return Fail("请使用 64 位 Windows（Windows 10/11 x64）。");
        string py = Path.Combine(root, "runtime", "python", "python.exe");
        string app = Path.Combine(root, "miner_system");
        string demo = Path.Combine(app, "miner_demo");
        if (!File.Exists(py)) return Fail("找不到内置 Python 运行时，请确认压缩包已完整解压，不要只复制 exe 一个文件。");
        if (!File.Exists(Path.Combine(demo, "api.py"))) return Fail("找不到程序代码目录 miner_system\\miner_demo，请确认压缩包完整解压。");
        try
        {
            Directory.CreateDirectory(Path.Combine(app, "runtime", "jobs", "_uploads"));
        }
        catch (Exception e)
        {
            return Fail("当前目录不可写，请把整个文件夹解压到普通可写位置（例如 D 盘或桌面）后再运行。\n" + e.Message);
        }

        int port = chosenPort;
        if (port < 0) port = FreeLoopbackPort();
        else if (!PortAvailable(port)) return Fail("指定端口 " + port + " 已被使用，请换一个 --port 或不要指定端口。");

        try
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = py;
            psi.Arguments = "-m uvicorn miner_demo.api:app --host 127.0.0.1 --port " + port + " --log-level info";
            psi.WorkingDirectory = app;
            psi.UseShellExecute = false;
            string oldPath = Environment.GetEnvironmentVariable("PATH");
            psi.EnvironmentVariables["PATH"] = Path.Combine(root, "runtime", "python") + ";" + Path.Combine(root, "runtime", "python", "Scripts") + ";" + (oldPath == null ? "" : oldPath);
            psi.EnvironmentVariables["PYTHONPATH"] = app;
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables.Remove("PYTHONHOME");
            psi.EnvironmentVariables.Remove("PYTHONSTARTUP");
            server = Process.Start(psi);
            if (server == null) return Fail("无法启动内置 Python 服务。");
            bool jobBound = AttachToKillOnCloseJob(server);
            if (!jobBound) Err("提示：未能启用窗口关闭自动清理；若关闭窗口后服务仍在，请按 Ctrl+C 或结束 python.exe。");
            AppDomain.CurrentDomain.ProcessExit += delegate(object s, EventArgs e) { ShutdownServer(); };
            Console.CancelKeyPress += delegate(object s, ConsoleCancelEventArgs e) { e.Cancel = true; ShutdownServer(); Environment.Exit(0); };
        }
        catch (Exception e) { return Fail("服务启动失败：" + e.Message); }

        string baseUrl = "http://127.0.0.1:" + port;
        Say("正在启动本地服务，请稍候...");
        DateTime deadline = DateTime.UtcNow.AddSeconds(90);
        bool ready = false;
        string last = "";
        while (DateTime.UtcNow < deadline)
        {
            if (server.HasExited) return Fail("本地服务已退出（退出码 " + server.ExitCode + "）。请查看上方日志；常见原因是 NVIDIA 驱动/CUDA 不可用。");
            if (TryGet(baseUrl + "/api/v1/health", 900, out last)) { ready = true; break; }
            Thread.Sleep(450);
        }
        if (!ready) { ShutdownServer(); return Fail("本地服务启动超时。请查看上方日志；若 90 秒仍无响应，可能是杀毒软件拦截或系统资源不足。"); }

        Say("本地服务已启动。正在加载模型（首次通常需要数秒到约二十秒）...");
        string meta = "";
        bool warmed = TryGet(baseUrl + "/api/v1/metadata", 300000, out meta);
        if (server.HasExited) return Fail("模型加载过程中服务退出（退出码 " + server.ExitCode + "）。请查看上方日志。");
        if (!warmed)
        {
            Err("模型加载探测未成功，服务返回：" + Excerpt(meta, 1800));
            Err("请确认本机为 Windows x64 + NVIDIA 显卡并已安装较新的显卡驱动；首次加载需要 8GB 级显存。");
            ShutdownServer();
            return Fail("模型加载失败，已停止本次服务。");
        }
        string hbody = ""; TryGet(baseUrl + "/api/v1/health", 2000, out hbody);
        Say("模型加载完成。设备: " + Excerpt(hbody, 500));
        Say("");
        Say("======================================================================");
        Say("  网页:     " + baseUrl + "/");
        Say("  API文档:  " + baseUrl + "/docs");
        Say("  请保持本窗口开启；关闭本窗口或按 Ctrl+C 即可停止本地服务。");
        Say("  本机只监听 127.0.0.1，不对外暴露端口。");
        Say("======================================================================");
        if (!noBrowser)
        {
            try
            {
                ProcessStartInfo web = new ProcessStartInfo(baseUrl + "/");
                web.UseShellExecute = true;
                Process.Start(web);
                Say("已调用系统默认浏览器打开网页。若未自动打开，请手动复制上面的网址。");
            }
            catch (Exception e) { Say("未能自动打开浏览器，请手动访问上面的网址。(" + e.Message + ")"); }
        }
        else Say("--no-browser: 未打开浏览器。");
        Say("");
        while (!server.HasExited) Thread.Sleep(450);
        Say("本地服务已退出（退出码 " + server.ExitCode + "）。");
        if (!noBrowser) { Console.WriteLine("按回车键关闭窗口..."); try { Console.ReadLine(); } catch { } }
        return server.ExitCode;
    }
}