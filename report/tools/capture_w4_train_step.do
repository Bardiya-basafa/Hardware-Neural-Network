# Figure: tb_nn_trainer XOR (2-4-1) - one complete training step (37 clocks):
# FWD -> OUT_DELTA -> BP_ACC/BP_MUL -> UPD -> FINISH, epoch 1, sample 0.
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR work.tb_nn_trainer
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
set D /tb_nn_trainer/u_dut
add wave -label clk      /tb_nn_trainer/clk
add wave -label start    /tb_nn_trainer/start
add wave -label train    /tb_nn_trainer/train
add wave -label lstart   $D/lstart
add wave -label state    $D/state
add wave -label l_cnt    -radix unsigned $D/l_cnt
add wave -label k_cnt    -radix unsigned $D/k_cnt
add wave -label j_cnt    -radix unsigned $D/j_cnt
add wave -label w_addr   -radix unsigned $D/w_addr
add wave -label mul_a    -radix decimal $D/mul_a
add wave -label mul_b    -radix decimal $D/mul_b
add wave -label prod     -radix decimal $D/prod
add wave -label bacc     -radix decimal $D/bacc
add wave -label d        -radix decimal $D/d
add wave -label "wm(8)"  -radix decimal $D/wm(8)
add wave -label "bm(4)"  -radix decimal $D/bm(4)
add wave -label "bm(0)"  -radix decimal $D/bm(0)
add wave -label done     /tb_nn_trainer/done
run 1100 ns
source capture_common.tcl
finish_capture 1520 520 {585ns 975ns}
