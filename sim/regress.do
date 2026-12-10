# ModelSim / Questa regression: the same 14 self-checking runs as `make`.
# Run from the project root:
#   vsim -c -do sim/regress.do                                   (all 14 runs)
#   vsim -c -do "set QUICK 1; do sim/regress.do"                 (unit TBs + XOR, like make quick)
#   vsim -c -do "set DATASETS {XOR SEG7}; do sim/regress.do"     (unit TBs + only these datasets)
# Compiles once with vcom -2008, runs every test bench without waveforms, and
# prints a PASS/FAIL table. The exit code is the number of failed runs (0 = all
# passed), so the script can be used in batch files and CI.
# Messages of each run are kept in build/modelsim/<tb>[_<DS>].log.
onbreak {resume}

if {![info exists QUICK]}    { set QUICK 0 }
if {![info exists DATASETS]} {
  set DATASETS [expr {$QUICK ? {XOR} : {XOR PARITY3 CIRCLE BLOBS3 SEG7}}]
}

if {[file exists work]} { vdel -lib work -all }
vlib work
# compile order: packages first, then bottom-up (same list as sim/modelsim.do)
if {[catch {
  vcom -2008 -quiet -work work \
    nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd activation_relu.vhd \
    activation_sigmoid.vhd activation_deriv.vhd neuron.vhd layer.vhd \
    nn_top.vhd nn_trainer.vhd nn_autotrain.vhd nn_train_top.vhd \
    tb/tb_ref_pkg.vhd tb/tb_activation.vhd tb/tb_neuron.vhd tb/tb_layer.vhd \
    tb/tb_nn_top.vhd tb/tb_nn_trainer.vhd tb/tb_nn_autotrain.vhd
}]} {
  echo "REGRESSION ABORTED: compilation failed"
  quit -f -code 99
}

# {test bench, dataset}; an empty dataset means the test bench has no DATASET generic
set runs {}
foreach tb {tb_activation tb_neuron tb_layer tb_nn_top} { lappend runs [list $tb ""] }
foreach tb [expr {$QUICK ? {tb_nn_trainer} : {tb_nn_trainer tb_nn_autotrain}}] {
  foreach ds $DATASETS { lappend runs [list $tb $ds] }
}

file mkdir build/modelsim
set results {}
set n_fail 0
set t_all [clock seconds]
foreach r $runs {
  lassign $r tb ds
  set name [expr {$ds eq "" ? $tb : "${tb}($ds)"}]
  set log  [expr {$ds eq "" ? "build/modelsim/$tb.log" : "build/modelsim/${tb}_$ds.log"}]
  file delete -force $log
  set gen  [expr {$ds eq "" ? {} : [list -gDATASET=$ds]}]
  set t0 [clock seconds]
  vsim -quiet -onfinish stop -assertfile $log {*}$gen work.$tb
  run -all
  quit -sim

  # PASS only if the test bench reported PASS and nothing failed
  set text ""
  if {[file exists $log]} { set f [open $log]; set text [read $f]; close $f }
  if {[string match "*: PASS*" $text] && ![regexp {\*\* (Failure|Error|Fatal)} $text]} {
    set status PASS
  } else {
    set status FAIL
    incr n_fail
  }
  lappend results [format "  %-4s  %-26s %4d s   %s" $status $name [expr {[clock seconds] - $t0}] $log]
}

echo ""
echo "==================== regression summary ===================="
foreach line $results { echo $line }
echo [format "  %d of %d runs passed in %d s" \
  [expr {[llength $runs] - $n_fail}] [llength $runs] [expr {[clock seconds] - $t_all}]]
echo [expr {$n_fail == 0 ? "  REGRESSION PASSED" : "  REGRESSION FAILED"}]
quit -f -code $n_fail
