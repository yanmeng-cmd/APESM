# Serialize only duplicate requests for this same point; different directories
# run concurrently. Never restart an already completed implementation.
if {[file exists trial_complete]} {puts "REUSE completed constrained trial"; exit}
set waited 0
while {[catch {open trial.lock {WRONLY CREAT EXCL}} lock_handle]} {
    if {[file exists trial_complete]} {puts "REUSE completed concurrent trial"; exit}
    after 1000
    incr waited
    if {$waited>7200} {error "Trial lock timeout; inspect existing process"}
}
puts $lock_handle [pid]
close $lock_handle
set_param general.maxThreads 8
source [lindex $argv 0]
set period [lindex $argv 1]
# read_xdc before synth_design: constraints are available during elaboration,
# timing-driven mapping and register retiming, not only after synthesis.
read_xdc [file normalize clock.xdc]
synth_design -top $top -part $part -mode out_of_context -generic $generics -retiming
set clocks [get_clocks -quiet clk]
if {[llength $clocks]!=1} {error "Author-derived clock was not loaded"}
if {abs([get_property PERIOD $clocks]-$period)>0.001} {error "Wrong synthesis clock"}
report_clocks -file synthesis_clocks.rpt
write_checkpoint -force synthesized.dcp
opt_design
place_design
route_design
report_utilization -file utilization.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_timing_summary -report_unconstrained -file timing.rpt
report_route_status -file route.rpt
check_timing -verbose -file check_timing.rpt
report_power -file power_default_activity.rpt
report_clocks -file implementation_clocks.rpt
write_checkpoint -force routed.dcp
write_verilog -force -mode funcsim routed_func.v
set f [open ports.tsv w]
foreach p [get_ports] {puts $f "[get_property NAME $p]\t[get_property DIRECTION $p]"}
close $f
set path [get_timing_paths -delay_type max -max_paths 1]
set regs [all_registers]
set hold [get_timing_paths -from $regs -to $regs -delay_type min -max_paths 1]
set f [open metrics.tsv w]
puts $f "top\tpart\tperiod_ns\tdatapath_ns\twns_ns\tinternal_whs_ns\tpower_method"
puts $f "$job\t$part\t$period\t[get_property DATAPATH_DELAY $path]\t[get_property SLACK $path]\t[get_property SLACK $hold]\tdefault_activity_estimate"
close $f

set done [open trial_complete w]
puts $done "completed"
close $done
file delete trial.lock
