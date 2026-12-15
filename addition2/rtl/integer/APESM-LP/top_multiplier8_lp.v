`timescale 1ns / 1ps

// Top-level 8x8 LP approximate multiplier.
module top_multiplier8_lp (
   input  wire [7:0] A_multiplicand,
   input  wire [7:0] B_multiplier,

   output wire [15:0] final_product
);

   wire [15:0] row0;
   wire [15:0] row1;
   wire carry_low_to_center;
   wire carry_center_to_high;

   pp_low_lp u_pp_low (
       .A_multiplicand_low(A_multiplicand[3:0]),
       .B_multiplier_low  (B_multiplier[3:0]),
       .final_first_stage1(row0[3:0]),
       .weight3_carry     (carry_low_to_center)
   );

   pp_center_lp u_pp_center (
       .A_multiplicand_center(A_multiplicand),
       .B_multiplier_center  (B_multiplier),
       .weight3_carry        (carry_low_to_center),
       .final_first_stage2   (row0[7:4]),
       .final_second_stage2  (row1[7:4]),
       .carry_center_to_high (carry_center_to_high)
   );

   pp_high_lp u_pp_high (
       .A_multiplicand_high(A_multiplicand[7:1]),
       .B_multiplier_high  (B_multiplier[7:1]),
       .carry_center_to_high(carry_center_to_high),
       .final_first_stage3   (row0[15:8]),
       .final_second_stage3  (row1[13:8])
   );

   assign final_product = {
       row0[15:4] + {2'b0, row1[13:4]},
       row0[3:0]
   };

endmodule




