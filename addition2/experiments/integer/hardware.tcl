source [lindex $argv 0]
set_param general.maxThreads [lindex $argv 1]
create_project -in_memory -part $part
foreach f $sources {
 if {[string match *.vhd $f]} {read_vhdl [list $f]} else {read_verilog [list $f]}
}
set args [list -top $top -part $part -flatten_hierarchy rebuilt -max_dsp 0]
if {[llength $generics]} {lappend args -generic $generics}
synth_design {*}$args
report_utilization -file utilization_synth.rpt
opt_design
place_design
route_design
report_route_status -file route_status.rpt
report_utilization -file utilization_routed.rpt
report_utilization -hierarchical -file utilization_hierarchical.rpt
report_timing_summary -report_unconstrained -max_paths 100 -file timing_summary.rpt
report_timing -from [all_inputs] -to [all_outputs] -max_paths 10 -file timing.rpt
report_power -file power_default.rpt
write_checkpoint -force routed.dcp
set fd [open metrics.tsv w]
puts $fd "tool\t[version -short]"
puts $fd "part\t$part"
foreach path [get_timing_paths -from [all_inputs] -to [all_outputs] -max_paths 1] {
 puts $fd "delay_ns\t[get_property DATAPATH_DELAY $path]"
 puts $fd "start\t[get_property STARTPOINT_PIN $path]"
 puts $fd "end\t[get_property ENDPOINT_PIN $path]"
}
puts $fd "ff\t[llength [get_cells -hier -filter {REF_NAME =~ FD*}]]"
puts $fd "dsp\t[llength [get_cells -hier -filter {REF_NAME =~ DSP*}]]"
close $fd
puts FRESH_REPRODUCTION_COMPLETE
exit
