`timescale 1ns / 1ps

/*

// Exact
|  Design    |  area   |  power(mW)  |  delay(ps) | 
|------------|---------|-------------|------------|
|    mul14   | 215 Lut |    1682     |  12.784    |  


 //{Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
|   Design   |  area   |  power(mW)  |  delay(ps) | 
|------------|---------|-------------|------------|
|    mul14   | 166 Lut |     1326    |  11.890    | 

*/

// Configuration:Exact
(* use_dsp = "no" *)
module multiplier14 (
   input  wire [13:0] A_multiplicand,
   input  wire [13:0] B_multiplier,
   output wire [27:0] final_product
);

assign final_product = A_multiplicand * B_multiplier;

endmodule



//  // Configuration: {Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
// (* use_dsp = "no" *)
//  module multiplier14 (
//      input  wire [13:0] A_multiplicand,
//      input  wire [13:0] B_multiplier,
//      output wire [27:0] final_product
//  );

//      // Split operands: 6-bit MSB, 8-bit LSB
//      wire [5:0] Ah = A_multiplicand[13:8];
//      wire [7:0] Al = A_multiplicand[7:0];
//      wire [5:0] Bh = B_multiplier[13:8];
//      wire [7:0] Bl = B_multiplier[7:0];

//      // 1. LSB Approximation: 8x8 APESM
//      wire [15:0] P_ll_approx;

//      top_multiplier8_lp u1 (
//          .A_multiplicand(Al),
//          .B_multiplier  (Bl),
//          .final_product (P_ll_approx)
//      );

//      // 2. Approximate Mid Terms: use the same low-power 8x8 block with zero-extension
//      wire [15:0] Ah_ext = {10'b0, Ah};
//      wire [15:0] Bh_ext = {10'b0, Bh};

//      wire [15:0] P_lh_approx;
//      wire [15:0] P_hl_approx;

//      top_multiplier8_lp u2 (
//          .A_multiplicand(Al),
//          .B_multiplier  (Bh_ext[7:0]),
//          .final_product (P_lh_approx)
//      );

//      top_multiplier8_lp u3 (
//          .A_multiplicand(Ah_ext[7:0]),
//          .B_multiplier  (Bl),
//          .final_product (P_hl_approx)
//      );

//      // 3. MSB Exact Logic
//      wire [11:0] P_hh_exact = Ah * Bh; // 6x6 -> 12-bit

//      // 4. Align and Shift to 28-bit
//      wire [27:0] P_ll_shifted = {12'b0, P_ll_approx};
//      wire [27:0] P_lh_shifted = {4'b0, P_lh_approx, 8'b0};
//      wire [27:0] P_hl_shifted = {4'b0, P_hl_approx, 8'b0};
//      wire [27:0] P_hh_shifted = {P_hh_exact, 16'b0};

//      // 5. Final Addition Tree
//      assign final_product = P_ll_shifted + P_lh_shifted + P_hl_shifted + P_hh_shifted;

//  endmodule
