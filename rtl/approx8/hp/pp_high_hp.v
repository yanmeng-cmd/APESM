`timescale 1ns / 1ps

// High-weight partial-product generator for the HP 8x8 multiplier.
module pp_high_hp (
    input wire [7:1] A_multiplicand_high,
    input wire [7:1] B_multiplier_high,
    input wire carry_center_to_high,
    output wire [7:0] final_first_stage3,
    output wire [6:0] final_second_stage3
);

  // LUT outputs and carry terms for the high-weight region.
  wire [15:0] high_terms;
  wire [9:0] high_carry_terms;

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_1 (
      .I0(1'b0),
      .I1(A_multiplicand_high[7]),
      .I2(A_multiplicand_high[6]),
      .I3(B_multiplier_high[1]),
      .I4(B_multiplier_high[2]),
      .I5(1'b1),
      .O5(high_carry_terms[0]),
      .O6(high_terms[0])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_2 (
      .I0(1'b0),
      .I1(A_multiplicand_high[5]),
      .I2(A_multiplicand_high[4]),
      .I3(B_multiplier_high[3]),
      .I4(B_multiplier_high[4]),
      .I5(1'b1),
      .O5(high_carry_terms[1]),
      .O6(high_terms[1])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_3 (
      .I0(1'b0),
      .I1(A_multiplicand_high[7]),
      .I2(A_multiplicand_high[6]),
      .I3(B_multiplier_high[2]),
      .I4(B_multiplier_high[3]),
      .I5(1'b1),
      .O5(high_carry_terms[2]),
      .O6(high_terms[2])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_4 (
      .I0(1'b0),
      .I1(A_multiplicand_high[5]),
      .I2(A_multiplicand_high[4]),
      .I3(B_multiplier_high[4]),
      .I4(B_multiplier_high[5]),
      .I5(1'b1),
      .O5(high_carry_terms[3]),
      .O6(high_terms[3])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_5 (
      .I0(1'b0),
      .I1(A_multiplicand_high[7]),
      .I2(A_multiplicand_high[6]),
      .I3(B_multiplier_high[3]),
      .I4(B_multiplier_high[4]),
      .I5(1'b1),
      .O5(high_carry_terms[4]),
      .O6(high_terms[4])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_6 (
      .I0(1'b0),
      .I1(A_multiplicand_high[5]),
      .I2(A_multiplicand_high[4]),
      .I3(B_multiplier_high[5]),
      .I4(B_multiplier_high[6]),
      .I5(1'b1),
      .O5(high_carry_terms[5]),
      .O6(high_terms[5])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_7 (
      .I0(1'b0),
      .I1(A_multiplicand_high[7]),
      .I2(A_multiplicand_high[6]),
      .I3(B_multiplier_high[4]),
      .I4(B_multiplier_high[5]),
      .I5(1'b1),
      .O5(high_carry_terms[6]),
      .O6(high_terms[6])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_8 (
      .I0(1'b0),
      .I1(A_multiplicand_high[5]),
      .I2(A_multiplicand_high[4]),
      .I3(B_multiplier_high[6]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_carry_terms[7]),
      .O6(high_terms[7])
  );

  LUT6_2 #(
      .INIT(64'hE6CC2A006CA06CA0)
  ) high_9 (
      .I0(A_multiplicand_high[3]),
      .I1(A_multiplicand_high[2]),
      .I2(B_multiplier_high[5]),
      .I3(B_multiplier_high[6]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_terms[8]),
      .O6(high_terms[9])
  );

  LUT6_2 #(
      .INIT(64'h8800000022AA8000)
  ) high_10 (
      .I0(A_multiplicand_high[3]),
      .I1(A_multiplicand_high[2]),
      .I2(B_multiplier_high[5]),
      .I3(B_multiplier_high[6]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_terms[10]),
      .O6(high_carry_terms[8])
  );

  LUT6_2 #(
      .INIT(64'hE6CC2A006CA06CA0)
  ) high_11 (
      .I0(A_multiplicand_high[7]),
      .I1(A_multiplicand_high[6]),
      .I2(B_multiplier_high[5]),
      .I3(B_multiplier_high[6]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_terms[11]),
      .O6(high_terms[12])
  );

  LUT6_2 #(
      .INIT(64'h8800000022AA8000)
  ) high_12 (
      .I0(A_multiplicand_high[7]),
      .I1(A_multiplicand_high[6]),
      .I2(B_multiplier_high[5]),
      .I3(B_multiplier_high[6]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_terms[13]),
      .O6(high_carry_terms[9])
  );

  LUT6_2 #(
      .INIT(64'hFF000000F0F00000)
  ) high_13 (
      .I0(1'b0),
      .I1(1'b0),
      .I2(A_multiplicand_high[1]),
      .I3(A_multiplicand_high[5]),
      .I4(B_multiplier_high[7]),
      .I5(1'b1),
      .O5(high_terms[14]),
      .O6(high_terms[15])
  );

  // First carry chain for weight 8 to 11.
  wire [3:0] high_propagation_even;
  wire [3:0] high_generate_even;
  wire       high_cin_even = 1'b0;
  wire [3:0] high_carry_even;
  wire [3:0] high_sum_even;

  assign high_propagation_even = {
    high_terms[6], high_terms[4], high_terms[2], high_terms[0]
  };
  assign high_generate_even = {
    high_carry_terms[6], high_carry_terms[4], high_carry_terms[2], high_carry_terms[0]
  };

  CARRY4 high_14 (
      .CO    (high_carry_even),
      .O     (high_sum_even),
      .CI    (high_cin_even),
      .CYINIT(1'b0),
      .DI    (high_generate_even),
      .S     (high_propagation_even)
  );

  // Second carry chain for weight 8 to 11.
  wire [3:0] high_propagation_odd;
  wire [3:0] high_generate_odd;
  wire       high_cin_odd = 1'b0;
  wire [3:0] high_carry_odd;
  wire [3:0] high_sum_odd;

  assign high_propagation_odd = {
    high_terms[7], high_terms[5], high_terms[3], high_terms[1]
  };
  assign high_generate_odd = {
    high_carry_terms[7], high_carry_terms[5], high_carry_terms[3], high_carry_terms[1]
  };

  CARRY4 high_15 (
      .CO    (high_carry_odd),
      .O     (high_sum_odd),
      .CI    (high_cin_odd),
      .CYINIT(1'b0),
      .DI    (high_generate_odd),
      .S     (high_propagation_odd)
  );

  wire [6:0] compressor_carry;
  wire [7:0] compressor_sum;

  // HP uses an extra XOR3 merge at this boundary: SUM = A ^ B ^ C
  assign compressor_sum[0] = carry_center_to_high;


//approx 4：2 compressor
  LUT6_2 #(
      .INIT(64'hFFFCFCC03CC3C33C)
  ) high_16 (
      .I0(1'b0),
      .I1(high_sum_even[0]),
      .I2(high_sum_odd[0]),
      .I3(high_terms[8]),
      .I4(high_terms[14]),
      .I5(1'b1),
      .O5(compressor_sum[1]),
      .O6(compressor_carry[0])
  );

  // approx 3：2 compressor: CARRY = A & (B | C); SUM = (A ^ (B | C)) | (B & C)
  assign compressor_carry[1] = high_sum_even[1] & (high_sum_odd[1] | high_terms[9]);
  assign compressor_sum[2] = (high_sum_even[1] ^ (high_sum_odd[1] | high_terms[9]))
                           | (high_sum_odd[1] & high_terms[9]);

  // approx 3：2 compressor: CARRY = A & (B | C); SUM = (A ^ (B | C)) | (B & C)
  assign compressor_carry[2] = high_sum_even[2] & (high_sum_odd[2] | high_terms[10]);
  assign compressor_sum[3] = (high_sum_even[2] ^ (high_sum_odd[2] | high_terms[10]))
                           | (high_sum_odd[2] & high_terms[10]);

  // approx 3：2 compressor: CARRY = A & (B | C); SUM = (A ^ (B | C)) | (B & C)
  assign compressor_carry[3] = high_sum_even[3] & (high_sum_odd[3] | high_carry_terms[8]);
  assign compressor_sum[4] = (high_sum_even[3] ^ (high_sum_odd[3] | high_carry_terms[8]))
                           | (high_sum_odd[3] & high_carry_terms[8]);

  // Full adder: SUM = A ^ B ^ C; CARRY = (A & B) | (A & C) | (B & C)
  assign compressor_sum[5] = high_terms[11] ^ high_carry_even[3] ^ high_carry_odd[3];
  assign compressor_carry[4] = (high_terms[11] & high_carry_even[3])
                             | (high_terms[11] & high_carry_odd[3])
                             | (high_carry_even[3] & high_carry_odd[3]);

  // half adder
  assign compressor_sum[6] = high_terms[15] ^ compressor_carry[3];
  assign compressor_carry[5] = high_terms[15] & compressor_carry[3];

  // half adder
  assign compressor_sum[7] = compressor_carry[4] ^ high_terms[12];
  assign compressor_carry[6] = compressor_carry[4] & high_terms[12];
  

  assign final_first_stage3 = {
    high_carry_terms[9],
    high_terms[13],
    compressor_sum[7],
    compressor_sum[5],
    compressor_sum[4],
    compressor_sum[3],
    compressor_sum[2],
    compressor_sum[1]
  };

  assign final_second_stage3 = {
    compressor_carry[6],
    compressor_carry[5],
    compressor_sum[6],
    compressor_carry[2],
    compressor_carry[1],
    compressor_carry[0],
    compressor_sum[0]
  };

endmodule
