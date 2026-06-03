`timescale 1ns / 1ps

/*
Mathematical Foundation (Cross-Multiplication Tiling):
A 10-bit operand can be decomposed into a 2-bit MSB and an 8-bit LSB:
  A = (Ah * 2^8) + Al   -> where Ah = A[9:8], Al = A[7:0]
  B = (Bh * 2^8) + Bl   -> where Bh = B[9:8], Bl = B[7:0]


Expanding the product P = A * B yields 4 partial products:
    P = [ (Ah * 2^8) + Al ] * [ (Bh * 2^8) + Bl ]
      = (Al*Bl) + (Al*Bh * 2^8) + (Ah*Bl * 2^8) + (Ah*Bh * 2^16)
        |_____|   |________________________|   |___________|
        Weight 2^0        Weight 2^8             Weight 2^16


|  Design    |  area   |  power(mW)  |  delay(ps) | 
|------------|---------|-------------|------------|   // Exact
|    mul10   | 112 Lut  |     836     |  10.482   | 


|   Design   |  area   |  power(mW)  |  delay(ps) | MRED(%) | NMED(%) |
|------------|---------|-------------|------------|---------|---------|   //{Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
|    mul10   | 101 Lut |     654     |  10.821    |  4.41   |  0.717  |

Under asymmetric bit-widths (e.g., 8×2), rigid module boundaries hinder EDA tools from trimming redundant zero-logic, 
leading to a paradoxical increase in hardware overhead. Conversely, a boundaryless monolithic architecture is far better
suited for automatic optimization by EDA tools

*/


// Configuration: Exact
(* use_dsp = "no" *)
module multiplier10 (
   input  wire [9:0] A_multiplicand,
   input  wire [9:0] B_multiplier,
   output wire [19:0] final_product
);

    assign final_product = A_multiplicand * B_multiplier;

endmodule




// // Configuration: {Exact(HH), Approx(HL), Approx(LH), Approx(LL)}
// (* use_dsp = "no" *)
// module multiplier10 (
//     input  wire [9:0]  A_multiplicand,
//     input  wire [9:0]  B_multiplier,
//     output wire [19:0] final_product
// );

//     wire [1:0] Ah = A_multiplicand[9:8];
//     wire [7:0] Al = A_multiplicand[7:0];
//     wire [1:0] Bh = B_multiplier[9:8];
//     wire [7:0] Bl = B_multiplier[7:0];

//     wire [7:0] Ah_ext = {6'b0, Ah};
//     wire [7:0] Bh_ext = {6'b0, Bh};

//     wire [15:0] P_low_raw;
//     wire [15:0] P_mid1_raw;
//     wire [15:0] P_mid2_raw;

//     top_multiplier8_lp u1 (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bl),
//         .final_product (P_low_raw)
//     );

//     top_multiplier8_hp u2 (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bh_ext),
//         .final_product (P_mid1_raw)
//     );

//     top_multiplier8_hp u3 (
//         .A_multiplicand(Ah_ext),
//         .B_multiplier  (Bl),
//         .final_product (P_mid2_raw)
//     );

//     (* use_dsp = "no" *) wire [3:0] P_high_raw = Ah * Bh; 

//     wire [19:0] P_low_ext  = {4'b0, P_low_raw};
//     wire [19:0] P_mid1_shf = (Bh == 2'b00) ? 20'b0 : {P_mid1_raw[11:0], 8'b0};
//     wire [19:0] P_mid2_shf = (Ah == 2'b00) ? 20'b0 : {P_mid2_raw[11:0], 8'b0};
//     wire [19:0] P_high_shf = {P_high_raw, 16'b0};

//     assign final_product = P_low_ext + P_mid1_shf + P_mid2_shf + P_high_shf;

// endmodule
