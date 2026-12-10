# Shared end of every capture_*.do: undock the Wave window, give it a fixed
# size, zoom, and tell capture_wave.ps1 that the picture is ready.
#   finish_capture <width> <height> full
#   finish_capture <width> <height> {<t1> <t2>}
proc finish_capture {w h zoom} {
  view -undock wave
  set win [winfo toplevel [view wave]]
  wm geometry $win ${w}x${h}+0+0
  update
  after 1500
  update
  if {$zoom eq "full"} {
    wave zoom full
  } else {
    wave zoom range [lindex $zoom 0] [lindex $zoom 1]
  }
  update
  set f [open capture.ready w]; close $f
}
