# Capture the ModelSim Wave window as a PNG.
#   powershell -ExecutionPolicy Bypass -File report/tools/capture_wave.ps1 -Do <capture_x.do> -Out <file.png> [-CropTop 140 -CropBottom 45]
# Run it from the folder that holds the compiled 'work' library. The .do file
# loads the test bench, adds the waves, runs, and calls finish_capture
# (capture_common.tcl), which sizes and zooms the Wave window and then creates
# the file 'capture.ready'.
param(
  [Parameter(Mandatory = $true)][string]$Do,
  [Parameter(Mandatory = $true)][string]$Out,
  [int]$CropTop = 140,       # pixels removed at the top (title bar, menus, toolbars)
  [int]$CropBottom = 45,    # pixels removed at the bottom
  [int]$TimeoutSec = 180
)

Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Text;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class W {
  public delegate bool EnumProc(IntPtr h, IntPtr p);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr p);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint f);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint f);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  public static List<IntPtr> Visible() {
    var r = new List<IntPtr>();
    EnumWindows((h, p) => { if (IsWindowVisible(h)) r.Add(h); return true; }, IntPtr.Zero);
    return r;
  }
  public static string Title(IntPtr h) { var s = new StringBuilder(512); GetWindowText(h, s, 512); return s.ToString(); }
}
"@

$ready = Join-Path (Get-Location) "capture.ready"
Remove-Item $ready -ErrorAction SilentlyContinue
$before = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(vsim|vish|vsimk)$' } | ForEach-Object { $_.Id })
$p = Start-Process -FilePath "vsim" -ArgumentList @("-gui", "-do", "`"do $Do`"") -PassThru

try {
  $t0 = Get-Date
  while (-not (Test-Path $ready)) {
    if (((Get-Date) - $t0).TotalSeconds -gt $TimeoutSec) { throw "timeout waiting for $ready" }
    Start-Sleep -Milliseconds 500
  }
  Start-Sleep -Seconds 2
  $ids = @(Get-Process | Where-Object { $_.ProcessName -match '^(vsim|vish|vsimk)$' -and $before -notcontains $_.Id } | ForEach-Object { $_.Id })
  $win = $null
  foreach ($h in [W]::Visible()) {
    [uint32]$wpid = 0; [void][W]::GetWindowThreadProcessId($h, [ref]$wpid)
    $title = [W]::Title($h)
    if ($ids -contains [int]$wpid -and $title -match '^Wave') { $win = $h; break }
  }
  if (-not $win) { throw "no undocked Wave window found (process ids: $ids)" }
  [void][W]::SetForegroundWindow($win)
  Start-Sleep -Seconds 3
  $r = New-Object W+RECT; [void][W]::GetWindowRect($win, [ref]$r)
  $bmp = New-Object System.Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $dc = $g.GetHdc(); [void][W]::PrintWindow($win, $dc, 2); $g.ReleaseHdc($dc); $g.Dispose()
  $w = $bmp.Width; $h = $bmp.Height - $CropTop - $CropBottom
  $crop = $bmp.Clone((New-Object System.Drawing.Rectangle 0, $CropTop, $bmp.Width, $h), $bmp.PixelFormat)
  $crop.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png); $crop.Dispose(); $bmp.Dispose()
  "saved $Out ($w x $h)"
}
finally {
  Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(vsim|vish|vsimk)$' -and $before -notcontains $_.Id } | Stop-Process -Force -ErrorAction SilentlyContinue
  Remove-Item $ready -ErrorAction SilentlyContinue
}
