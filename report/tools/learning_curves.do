# Per-epoch learning curve of tb_nn_trainer, taken from the simulation itself.
#   vsim -c -do "set DS XOR; do report/tools/learning_curves.do"   (from the project root)
# Writes report/data/curve_<DS>.csv : epoch,correct,max_err,sum_err  (errors in Q4.4 LSBs)
# tb_nn_trainer sets n_correct / max_err / sum_abs_err at the end of every epoch's
# evaluation pass and then increments epoch. So when epoch changes to e, the score
# signals hold the result of epoch e-1; the last epoch is written after run -all.
onbreak {resume}
if {![info exists DS]}  { set DS XOR }
if {![info exists OUT]} { set OUT report/data }
if {![file exists work/_info]} {
  vlib work
  vcom -2008 -quiet -work work \
    nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd activation_relu.vhd \
    activation_sigmoid.vhd activation_deriv.vhd neuron.vhd layer.vhd \
    nn_top.vhd nn_trainer.vhd nn_autotrain.vhd nn_train_top.vhd \
    tb/tb_ref_pkg.vhd tb/tb_nn_trainer.vhd
}
vsim -quiet -onfinish stop -gDATASET=$DS work.tb_nn_trainer
file mkdir $OUT
set fh [open $OUT/curve_$DS.csv w]
puts $fh "epoch,correct,max_err,sum_err"
proc score_line {e} {
  return "$e,[examine -radix decimal /tb_nn_trainer/n_correct],[examine -radix decimal /tb_nn_trainer/max_err],[examine -radix decimal /tb_nn_trainer/sum_abs_err]"
}
when -label score {/tb_nn_trainer/epoch'event} {
  set e [examine -radix decimal /tb_nn_trainer/epoch]
  if {$e > 1} { puts $fh [score_line [expr {$e - 1}]] }
}
run -all
puts $fh [score_line [examine -radix decimal /tb_nn_trainer/epoch]]
close $fh
quit -sim
