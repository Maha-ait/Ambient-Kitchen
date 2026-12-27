// .NET Framework 4.8 is included with supported Windows 10/11 installations.
// This executable has its APK and USB tools embedded. It writes only beside
// itself on D: and gives ADB an isolated server, log and temp directory.
// Windows ADB ignores home overrides; USB mode requires an existing user key
// and refuses to start a server that would create a new key on the system drive.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class InstallScanner
{
    private static readonly string Root = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "OfflineRetailScanner");
    private static readonly string State = Path.Combine(Root, "installer-state");
    private static readonly string Adb = Path.Combine(Root, "usb", "adb.exe");
    private const string Port = "5047";
    private static TextBox output;
    private static Button install;
    private static bool busy;

    [STAThread]
    private static int Main(string[] args)
    {
        if (!string.Equals(Path.GetPathRoot(Root), "D:\\", StringComparison.OrdinalIgnoreCase))
        {
            MessageBox.Show("Move this installer to D: and open it there. Its files stay on D:.", "Offline Retail Scanner");
            return 1;
        }
        try
        {
            if (args.Length == 1 && args[0] == "/verify")
            {
                Extract();
                string version = RunAdb("version", 10000);
                File.WriteAllText(Path.Combine(Root, "installer-verification.txt"), "Embedded checksums verified.\r\n" + version);
                return 0;
            }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            var window = new Form { Text = "Offline Retail Scanner — Android installer", Width = 690, Height = 550,
                StartPosition = FormStartPosition.CenterScreen, MinimumSize = new Size(560, 470), Font = new Font("Segoe UI", 10) };
            var heading = new Label { Text = "Install Offline Retail Scanner", Dock = DockStyle.Top, Height = 57,
                Padding = new Padding(18, 15, 10, 0), Font = new Font("Segoe UI", 16, FontStyle.Bold) };
            var instructions = new Label { Text = "1. Connect one unlocked Android phone with a USB data cable.\r\n2. Enable Developer options → USB debugging on the phone.\r\n3. Click Install, then accept ‘Allow USB debugging’ on the phone.",
                Dock = DockStyle.Top, Height = 98, Padding = new Padding(20, 5, 15, 0) };
            output = new TextBox { Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical, Dock = DockStyle.Fill,
                BackColor = Color.White, Font = new Font("Consolas", 9), Margin = new Padding(18) };
            install = new Button { Text = "Install and open scanner", Dock = DockStyle.Bottom, Height = 49 };
            var footer = new Label { Text = "App files and installer logs stay on D:. No Android Studio required.",
                Dock = DockStyle.Bottom, Height = 34, Padding = new Padding(12, 7, 0, 0), Font = new Font("Segoe UI", 9) };
            window.Controls.Add(output); window.Controls.Add(instructions); window.Controls.Add(heading);
            window.Controls.Add(footer); window.Controls.Add(install);
            install.Click += async delegate
            {
                if (busy) return;
                busy = true; install.Enabled = false;
                try { await Task.Run((Action)Install); }
                catch (Exception error) { Log("\r\n" + error.Message); }
                finally { busy = false; install.Enabled = true; }
            };
            window.FormClosing += delegate(object sender, FormClosingEventArgs e)
            {
                if (busy) { e.Cancel = true; Log("Installation is running. Please wait for it to finish."); }
            };
            Log("The app scans barcodes and the bundled produce classes offline.\r\nExisting saved scans are retained when upgrading a matching build.\r\n");
            Application.Run(window);
            return 0;
        }
        catch (Exception error)
        {
            if (args.Length == 0) MessageBox.Show(error.Message, "Installer could not start");
            else Console.Error.WriteLine(error.ToString());
            return 1;
        }
    }

    private static void Extract()
    {
        Directory.CreateDirectory(Root);
        Directory.CreateDirectory(State);
        Directory.CreateDirectory(Path.Combine(State, "temp"));
        using (var embedded = Assembly.GetExecutingAssembly().GetManifestResourceStream("scanner.payload"))
        using (var zip = new ZipArchive(embedded, ZipArchiveMode.Read))
        {
            var hashes = new Dictionary<string, string>(StringComparer.Ordinal);
            using (var reader = new StreamReader(zip.GetEntry("SHA256SUMS.txt").Open(), Encoding.UTF8))
            {
                string line;
                while ((line = reader.ReadLine()) != null)
                {
                    if (line.Length < 67 || line[64] != ' ' || line[65] != ' ') throw new InvalidDataException("Invalid embedded checksum list.");
                    hashes.Add(line.Substring(66), line.Substring(0, 64));
                }
            }
            foreach (var entry in zip.Entries)
            {
                if (entry.FullName == "SHA256SUMS.txt") continue;
                string expected;
                if (!hashes.TryGetValue(entry.FullName, out expected)) throw new InvalidDataException("Unexpected embedded file.");
                string destination = Path.GetFullPath(Path.Combine(Root, entry.FullName.Replace('/', Path.DirectorySeparatorChar)));
                if (!destination.StartsWith(Root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Invalid embedded file path.");
                if (File.Exists(destination) && Hash(destination) == expected) continue;
                Directory.CreateDirectory(Path.GetDirectoryName(destination));
                string temporary = destination + ".partial";
                using (var source = entry.Open()) using (var target = File.Create(temporary)) source.CopyTo(target);
                if (Hash(temporary) != expected) throw new InvalidDataException("Embedded file checksum mismatch: " + entry.FullName);
                if (File.Exists(destination)) File.Delete(destination);
                File.Move(temporary, destination);
            }
            foreach (string filename in hashes.Keys)
                if (zip.GetEntry(filename) == null) throw new InvalidDataException("Missing embedded file.");
        }
    }

    private static string Hash(string path)
    {
        using (var sha = SHA256.Create()) using (var stream = File.OpenRead(path))
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    private static string RunAdb(string arguments, int timeout)
    {
        var start = new ProcessStartInfo(Adb, "-P " + Port + " " + arguments)
        { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
          RedirectStandardError = true, WorkingDirectory = Root };
        start.EnvironmentVariables["ANDROID_ADB_LOG_PATH"] = Path.Combine(State, "adb.log");
        start.EnvironmentVariables["ADB_MDNS_AUTO_CONNECT"] = "0";
        start.EnvironmentVariables["TEMP"] = Path.Combine(State, "temp");
        start.EnvironmentVariables["TMP"] = Path.Combine(State, "temp");
        using (var process = Process.Start(start))
        {
            var stdout = process.StandardOutput.ReadToEndAsync();
            var stderr = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(timeout)) { process.Kill(); throw new TimeoutException("USB command timed out. Reconnect the phone and try again."); }
            Task.WaitAll(stdout, stderr);
            string result = stdout.Result + stderr.Result;
            if (process.ExitCode != 0) throw new InvalidOperationException(result.Trim());
            return result;
        }
    }

    private static void Install()
    {
        Log("Verifying and preparing the bundled app and USB tools on D:…");
        Extract();
        try
        {
            string existingKey = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".android", "adbkey");
            if (!File.Exists(existingKey))
                throw new InvalidOperationException("USB installation needs an existing Android debugging key. This installer will not create one on C:. Copy OfflineRetailScanner.apk from the extracted folder to your phone and open it there to install.");
            Log("Checking the USB phone. Accept its authorization prompt if shown.");
            string serial = null;
            for (int attempt = 0; attempt < 25; attempt++)
            {
                string devices = RunAdb("devices -l", 12000);
                try
                {
                    if (RunAdb("-d get-state", 10000).Trim() == "device")
                    {
                        serial = RunAdb("-d get-serialno", 10000).Trim();
                        break;
                    }
                }
                catch (InvalidOperationException error)
                {
                    if (error.Message.Contains("more than one"))
                        throw new InvalidOperationException("Connect only one USB phone, then click Install again.");
                }
                if (attempt == 0) Log(devices.Trim());
                System.Threading.Thread.Sleep(1000);
            }
            if (serial == null) throw new InvalidOperationException("No authorized USB phone was found. Check the cable, unlock the phone and allow USB debugging. Close other USB debugging tools, then click Install again. Some phones also require an ‘Install via USB’ setting.");
            // ADB-provided serial identifiers are restricted before interpolation into arguments.
            foreach (char c in serial) if (!char.IsLetterOrDigit(c) && c != '-' && c != '_' && c != '.')
                throw new InvalidDataException("Unexpected USB serial format.");
            string select = "-s " + serial + " ";
            int sdk;
            if (!int.TryParse(RunAdb(select + "shell getprop ro.build.version.sdk", 10000).Trim(), out sdk) || sdk < 26)
                throw new InvalidOperationException("This scanner requires Android 8.0 or newer.");
            Log("Installing the scanner. Keep the phone connected…");
            Log(RunAdb(select + "install -r \"" + Path.Combine(Root, "OfflineRetailScanner.apk") + "\"", 180000).Trim());
            try { RunAdb(select + "shell pm grant in.offline.retailscanner android.permission.CAMERA", 10000); }
            catch { Log("Allow Camera access when the app asks."); }
            Log(RunAdb(select + "shell am start -W -n in.offline.retailscanner/.ui.MainActivity", 30000).Trim());
            Log("\r\nInstalled and opened. You can disconnect USB and scan offline.");
        }
        finally
        {
            // Only this installer's isolated server is stopped; other ADB sessions are untouched.
            try { RunAdb("kill-server", 10000); } catch { }
        }
    }

    private static void Log(string message)
    {
        if (output == null) return;
        if (output.InvokeRequired) { output.Invoke((Action<string>)Log, message); return; }
        output.AppendText(message + Environment.NewLine);
    }
}
