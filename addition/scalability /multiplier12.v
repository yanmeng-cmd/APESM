`timescale 1ns / 1ps

/*

|  Design    |  area   |  power(mW)  |  delay(ps) | 
|------------|---------|-------------|------------|   // Exact
|    mul12   | 159 Lut |     1180    |    11.14   | 


|   Design   |  area   |  power(mW)  |  delay(ps) | 
|------------|---------|-------------|------------| // {Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
|    mul12   | 136 Lut |     952     |  10.644    |  

*/


// Configuration: Exact
(* use_dsp = "no" *)
module multiplier12 (
   input  wire [11:0] A_multiplicand,
   input  wire [11:0] B_multiplier,
   output wire [23:0] final_product
);

    assign final_product = A_multiplicand * B_multiplier;

endmodule




// // Configuration: {Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
// (* use_dsp = "no" *)
// module multiplier12 (
//     input  wire [11:0] A_multiplicand,
//     input  wire [11:0] B_multiplier,
//     output wire [23:0] final_product
// );
//
//     wire [3:0] Ah = A_multiplicand[11:8];
//     wire [7:0] Al = A_multiplicand[7:0];
//     wire [3:0] Bh = B_multiplier[11:8];
//     wire [7:0] Bl = B_multiplier[7:0];
//
//     wire [7:0] Ah_ext = {4'b0, Ah};
//     wire [7:0] Bh_ext = {4'b0, Bh};
//
//     wire [15:0] P_ll_approx;
//     wire [15:0] P_lh_approx;
//     wire [15:0] P_hl_approx;
//
//     top_multiplier8_lp u1 (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bl),
//         .final_product (P_ll_approx)
//     );
//
//     top_multiplier8_lp u2 (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bh_ext),
//         .final_product (P_lh_approx)
//     );
//
//     top_multiplier8_lp u3 (
//         .A_multiplicand(Ah_ext),
//         .B_multiplier  (Bl),
//         .final_product (P_hl_approx)
//     );
//
//     (* use_dsp = "no" *) wire [7:0] P_hh_exact = Ah * Bh; // 4x4 -> 8-bit
//
//     wire [23:0] P_ll_shifted = {8'b0, P_ll_approx};
//     wire [23:0] P_lh_shifted = {P_lh_approx, 8'b0};
//     wire [23:0] P_hl_shifted = {P_hl_approx, 8'b0};
//     wire [23:0] P_hh_shifted = {P_hh_exact, 16'b0};
//
//     assign final_product = P_ll_shifted + P_lh_shifted + P_hl_shifted + P_hh_shifted;
//
// endmodule
