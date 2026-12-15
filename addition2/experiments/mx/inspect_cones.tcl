# Read-only inspection of existing routed checkpoints. No optimization or RTL changes.
set_param general.maxThreads 4
set checkpoint [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
open_checkpoint $checkpoint
set fp [open $out/primitive_cells.tsv w]
puts $fp "name\tref_name\tprimitive_type\tloc\tbel"
foreach c [get_cells -hierarchical -filter {IS_PRIMITIVE == 1}] {
 puts $fp "[get_property NAME $c]\t[get_property REF_NAME $c]\t[get_property PRIMITIVE_TYPE $c]\t[get_property LOC $c]\t[get_property BEL $c]"
}
close $fp
set fp [open $out/logic_cones.tsv w]
puts $fp "group\tname\tref_name\tloc\tbel"
foreach {group expression} {
 product {NAME =~ *prd_fi_stage1_reg* || NAME =~ *product_stage1_reg* || NAME =~ *r_prod_s1_reg*}
 alignment {NAME =~ *prd_shifted_reg*}
 accumulation {NAME =~ *acc_reg_reg* || NAME =~ *o_acc_reg*}
 output {NAME =~ *bf16_result_reg* || NAME =~ *result_reg*}
} {
 set regs [get_cells -hierarchical -quiet -filter "IS_SEQUENTIAL == 1 && ($expression)"]
 if {[llength $regs] == 0} {continue}
 set pins [get_pins -quiet -of_objects $regs -filter {REF_PIN_NAME == D}]
 if {[llength $pins] == 0} {continue}
 foreach c [all_fanin -flat -only_cells -to $pins] {
  if {![string match LUT* [get_property REF_NAME $c]]} {continue}
  puts $fp "$group\t[get_property NAME $c]\t[get_property REF_NAME $c]\t[get_property LOC $c]\t[get_property BEL $c]"
 }
}
set ports [get_ports -quiet -filter {DIRECTION == OUT && NAME =~ bf16_result*}]
if {[llength $ports]} {
 foreach c [all_fanin -flat -only_cells -to $ports] {
  if {![string match LUT* [get_property REF_NAME $c]]} {continue}
  puts $fp "output_ports\t[get_property NAME $c]\t[get_property REF_NAME $c]\t[get_property LOC $c]\t[get_property BEL $c]"
 }
}
close $fp
report_timing -delay_type max -max_paths 10 -path_type full -input_pins -file $out/critical_paths.rpt
set regs [all_registers]
report_timing -from $regs -to $regs -delay_type max -max_paths 10 -path_type full -input_pins -file $out/internal_paths.rpt
close_design
