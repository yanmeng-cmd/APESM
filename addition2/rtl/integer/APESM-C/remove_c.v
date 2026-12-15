`timescale 1ns/1ps
// CP-focused APESM-HP ablation: remove_c. No DSE or inferred multiplier.
module remove_c(input wire [7:0] a,b,output wire [15:0] p);

    function [1:0] fa;
        input x,y,z;
        begin fa={(x&y)|(x&z)|(y&z),x^y^z}; end
    endfunction
    function [1:0] ha;
        input x,y;
        begin ha={x&y,x^y}; end
    endfunction
    function [1:0] approx32;
        input x,y,z;
        begin approx32={x&(y|z),(x^(y|z))|(y&z)}; end
    endfunction
    function [1:0] encoding;
        input x,y,z,e;
        begin encoding={(x&(y|z))|(z&(y|~e)),
            (x&y&z)|(~x&(y^e))|(~e&~y&x)}; end
    endfunction
    // A is copied verbatim from source LUTs and both PP-generation CARRY4 chains.
    wire weight3_carry;
    wire [3:0] low_terms;

    LUT6_2 #(
        .INIT(64'hFCCCF000C0C0C0C0)
  ) low_1 (
      .I0(1'b0),
      .I1(a[0]),
      .I2(b[0]),
      .I3(a[1]),
      .I4(b[1]),
      .I5(1'b1),
      .O5(low_terms[0]),
      .O6(low_terms[1])
    );

    LUT6 #(
        .INIT(64'hFEEEFAAAFCCCF000)
    ) low_2 (
        .I0(a[0]),
        .I1(a[1]),
        .I2(a[2]),
        .I3(b[0]),
        .I4(b[1]),
        .I5(b[2]),
        .O (low_terms[2])
    );

    LUT6 #(
        .INIT(64'hFEEEFAAAFCCCF000)
    ) low_3 (
        .I0(a[1]),
        .I1(a[2]),
        .I2(a[3]),
        .I3(b[0]),
        .I4(b[1]),
        .I5(b[2]),
        .O (low_terms[3])
    );

    LUT6 #(
        .INIT(64'hE888A000C0000000)
    ) low_4 (
        .I0(a[1]),
        .I1(a[2]),
        .I2(a[3]),
        .I3(b[0]),
        .I4(b[1]),
        .I5(b[2]),
        .O (weight3_carry)
    );


  wire [13:0] center_terms;
  wire [3:0] center_err;

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_1 (
      .I0(1'b0),
      .I1(a[4]),
      .I2(a[3]),
      .I3(b[0]),
      .I4(b[1]),
      .I5(1'b1),
      .O5(center_err[0]),
      .O6(center_terms[0])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_2 (
      .I0(a[1]),
      .I1(a[2]),
      .I2(a[3]),
      .I3(b[2]),
      .I4(b[3]),
      .I5(1'b1),
      .O5(center_terms[1]),
      .O6(center_terms[2])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000CC00CC00)
  ) center_3 (
      .I0(1'b0),
      .I1(a[0]),
      .I2(a[1]),
      .I3(b[4]),
      .I4(b[5]),
      .I5(1'b1),
      .O5(center_terms[3]),
      .O6(center_terms[4])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_4 (
      .I0(1'b0),
      .I1(a[5]),
      .I2(a[4]),
      .I3(b[0]),
      .I4(b[1]),
      .I5(1'b1),
      .O5(center_err[1]),
      .O6(center_terms[5])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_5 (
      .I0(1'b0),
      .I1(a[6]),
      .I2(a[5]),
      .I3(b[0]),
      .I4(b[1]),
      .I5(1'b1),
      .O5(center_err[2]),
      .O6(center_terms[6])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_6 (
      .I0(a[3]),
      .I1(a[4]),
      .I2(a[5]),
      .I3(b[2]),
      .I4(b[3]),
      .I5(1'b1),
      .O5(center_terms[7]),
      .O6(center_terms[8])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_7 (
      .I0(a[1]),
      .I1(a[2]),
      .I2(a[3]),
      .I3(b[4]),
      .I4(b[5]),
      .I5(1'b1),
      .O5(center_terms[9]),
      .O6(center_terms[10])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000CC00CC00)
  ) center_8 (
      .I0(1'b0),
      .I1(a[0]),
      .I2(a[1]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(center_terms[11]),
      .O6(center_terms[12])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_9 (
      .I0(1'b0),
      .I1(a[7]),
      .I2(a[6]),
      .I3(b[0]),
      .I4(b[1]),
      .I5(1'b1),
      .O5(center_err[3]),
      .O6(center_terms[13])
  );


  wire [15:0] high_terms;
  wire [9:0] high_carry_terms;

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_1 (
      .I0(1'b0),
      .I1(a[7]),
      .I2(a[6]),
      .I3(b[1]),
      .I4(b[2]),
      .I5(1'b1),
      .O5(high_carry_terms[0]),
      .O6(high_terms[0])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_2 (
      .I0(1'b0),
      .I1(a[5]),
      .I2(a[4]),
      .I3(b[3]),
      .I4(b[4]),
      .I5(1'b1),
      .O5(high_carry_terms[1]),
      .O6(high_terms[1])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_3 (
      .I0(1'b0),
      .I1(a[7]),
      .I2(a[6]),
      .I3(b[2]),
      .I4(b[3]),
      .I5(1'b1),
      .O5(high_carry_terms[2]),
      .O6(high_terms[2])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_4 (
      .I0(1'b0),
      .I1(a[5]),
      .I2(a[4]),
      .I3(b[4]),
      .I4(b[5]),
      .I5(1'b1),
      .O5(high_carry_terms[3]),
      .O6(high_terms[3])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_5 (
      .I0(1'b0),
      .I1(a[7]),
      .I2(a[6]),
      .I3(b[3]),
      .I4(b[4]),
      .I5(1'b1),
      .O5(high_carry_terms[4]),
      .O6(high_terms[4])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_6 (
      .I0(1'b0),
      .I1(a[5]),
      .I2(a[4]),
      .I3(b[5]),
      .I4(b[6]),
      .I5(1'b1),
      .O5(high_carry_terms[5]),
      .O6(high_terms[5])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_7 (
      .I0(1'b0),
      .I1(a[7]),
      .I2(a[6]),
      .I3(b[4]),
      .I4(b[5]),
      .I5(1'b1),
      .O5(high_carry_terms[6]),
      .O6(high_terms[6])
  );

  LUT6_2 #(
      .INIT(64'h3CF0CC00C0000000)
  ) high_8 (
      .I0(1'b0),
      .I1(a[5]),
      .I2(a[4]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(high_carry_terms[7]),
      .O6(high_terms[7])
  );

  LUT6_2 #(
      .INIT(64'hE6CC2A006CA06CA0)
  ) high_9 (
      .I0(a[3]),
      .I1(a[2]),
      .I2(b[5]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(high_terms[8]),
      .O6(high_terms[9])
  );

  LUT6_2 #(
      .INIT(64'h8800000022AA8000)
  ) high_10 (
      .I0(a[3]),
      .I1(a[2]),
      .I2(b[5]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(high_terms[10]),
      .O6(high_carry_terms[8])
  );

  LUT6_2 #(
      .INIT(64'hE6CC2A006CA06CA0)
  ) high_11 (
      .I0(a[7]),
      .I1(a[6]),
      .I2(b[5]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(high_terms[11]),
      .O6(high_terms[12])
  );

  LUT6_2 #(
      .INIT(64'h8800000022AA8000)
  ) high_12 (
      .I0(a[7]),
      .I1(a[6]),
      .I2(b[5]),
      .I3(b[6]),
      .I4(b[7]),
      .I5(1'b1),
      .O5(high_terms[13]),
      .O6(high_carry_terms[9])
  );

  LUT6_2 #(
      .INIT(64'hFF000000F0F00000)
  ) high_13 (
      .I0(1'b0),
      .I1(1'b0),
      .I2(a[1]),
      .I3(a[5]),
      .I4(b[7]),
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


    // Stage 1, CP columns 4..7: original ordered data-input groups.
    wire [3:0] cp_s,cp_c;
    assign {cp_c[0],cp_s[0]}=encoding(center_terms[3],center_terms[1],center_terms[0],center_err[0]);
    assign {cp_c[1],cp_s[1]}=encoding(center_terms[4],center_terms[2],center_terms[5],center_err[1]);
    assign {cp_c[2],cp_s[2]}=encoding(center_terms[9],center_terms[7],center_terms[6],center_err[2]);
    assign {cp_c[3],cp_s[3]}=encoding(center_terms[10],center_terms[8],center_terms[13],center_err[3]);
    // MSP compressors are unchanged: original approximate 4:2 and three 3:2s.
    wire [3:0] hs,hc;
    LUT6_2 #(.INIT(64'hFFFCFCC03CC3C33C)) approx42_col8(.I0(1'b0),.I1(high_sum_even[0]),.I2(high_sum_odd[0]),.I3(high_terms[8]),.I4(high_terms[14]),.I5(1'b1),.O5(hs[0]),.O6(hc[0]));
    assign {hc[1],hs[1]}=approx32(high_sum_even[1],high_sum_odd[1],high_terms[9]);
    assign {hc[2],hs[2]}=approx32(high_sum_even[2],high_sum_odd[2],high_terms[10]);
    assign {hc[3],hs[3]}=approx32(high_sum_even[3],high_sum_odd[3],high_carry_terms[8]);
    // The original independent exact FA at column 12 is retained.
    wire s12,c13;
    assign {c13,s12}=fa(high_terms[11],high_carry_even[3],high_carry_odd[3]);
    // Stage 2 is parallel exact CSA: 3 inputs -> FA, 2 inputs -> HA.
    // Restore A0*B6 to weight 6; do not use the old C7 fusion/truncation.
    // Stage-2 carries are final-row bits, never inputs of another stage-2 cell.
    wire s2_c6,c2_c7,s2_c7,c2_c8,s2_c8,c2_c9,s2_c9,c2_c10;
    wire s2_c10,c2_c11,s2_c11,c2_c12,s2_c12,c2_c13,s2_c13,c2_c14;
    assign {c2_c7,s2_c6}=fa(cp_s[2],center_terms[11],cp_c[1]);
    assign {c2_c8,s2_c7}=fa(cp_s[3],center_terms[12],cp_c[2]);
    assign {c2_c9,s2_c8}=ha(hs[0],cp_c[3]);
    assign {c2_c10,s2_c9}=ha(hs[1],hc[0]);
    assign {c2_c11,s2_c10}=ha(hs[2],hc[1]);
    assign {c2_c12,s2_c11}=ha(hs[3],hc[2]);
    assign {c2_c13,s2_c12}=fa(s12,high_terms[15],hc[3]);
    assign {c2_c14,s2_c13}=ha(high_terms[12],c13);
    wire [16:0] final_row0={1'b0,high_carry_terms[9],high_terms[13],s2_c13,s2_c12,s2_c11,s2_c10,s2_c9,s2_c8,s2_c7,s2_c6,cp_s[1],cp_s[0],low_terms[3],low_terms[2],low_terms[1],low_terms[0]};
    wire [16:0] final_row1={1'b0,1'b0,c2_c14,c2_c13,c2_c12,c2_c11,c2_c10,c2_c9,c2_c8,c2_c7,1'b0,cp_c[0],weight3_carry,1'b0,1'b0,1'b0,1'b0};
    wire [17:0] final_sum={1'b0,final_row0}+{1'b0,final_row1};
    assign p=final_sum[15:0]; // Only final output-width truncation.
endmodule
