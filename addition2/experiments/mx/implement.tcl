set max_threads 1
if {[info exists ::env(APESM_VIVADO_THREADS)]} {set max_threads $::env(APESM_VIVADO_THREADS)}
if {$max_threads < 1 || $max_threads > 8} {error "Invalid Vivado thread count"}
set_param general.maxThreads $max_threads
set checkpoint [lindex $argv 0]
set period [lindex $argv 1]
open_checkpoint $checkpoint
create_clock -name core_clk -period $period [get_ports -filter {DIRECTION == IN && NAME =~ *clk*}]
opt_design
place_design
route_design
report_timing_summary -file timing.rpt
report_power -file power_vectorless.rpt
set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
set regs [all_registers]
set internal_hold [get_timing_paths -from $regs -to $regs -delay_type min -max_paths 1]
report_timing -from $regs -to $regs -delay_type min -max_paths 5 -file internal_hold.rpt
set fp [open trial.tsv w]
puts $fp "period_ns\twns_ns\twhs_ns\tinternal_whs_ns"
puts $fp "$period\t[get_property SLACK $setup]\t[get_property SLACK $hold]\t[get_property SLACK $internal_hold]"
close $fp

report_utilization -file utilization.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_clocks -file clocks.rpt
write_checkpoint -force routed.dcp
write_verilog -force -mode funcsim routed_func.v
