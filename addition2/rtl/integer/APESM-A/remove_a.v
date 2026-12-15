`timescale 1ns/1ps
// Remove-A: full exact 8->4 front end; retain the HP CP encoding function.
// No Err generator: tie the original encoding input to zero, do not use an FA.
// MSP approximate cells and C column roles retained; all supplementary cells exact.
module remove_a(input wire [7:0] a,b,output wire [15:0] p);

    function [1:0] fa;
        input x,y,z;
        begin fa={(x&y)|(x&z)|(y&z),x^y^z}; end
    endfunction
    function [1:0] ha;
        input x,y;
        begin ha={x&y,x^y}; end
    endfunction
    function [2:0] exact42;
        input x,y,z,w;
        reg [1:0] t,u;
        begin t=fa(x,y,z); u=ha(t[0],w); exact42={u[1],t[1],u[0]}; end
    endfunction
    function [1:0] approx32;
        input x,y,z;
        begin approx32={x&(y|z),(x^(y|z))|(y&z)}; end
    endfunction
    // Same ordered (lower, middle, upper, Err) function as the HP baseline.
    function [1:0] encoding;
        input x,y,z,e;
        begin encoding={(x&(y|z))|(z&(y|~e)),
                        (x&y&z)|(~x&(y^e))|(~e&~y&x)}; end
    endfunction

    // Exact eight shifted AND rows, fixed CSA grouping: 8 -> 6 -> 4.
    wire [16:0] pp[0:7];
    genvar i;
    generate for(i=0;i<8;i=i+1) begin: g_pp
        assign pp[i]={9'b0,(a&{8{b[i]}})}<<i;
    end endgenerate
    wire [16:0] s0,c0,s1,c1,r0,r1,r2,r3;
    wire [16:0] m0=(pp[0]&pp[1])|(pp[0]&pp[2])|(pp[1]&pp[2]);
    wire [16:0] m1=(pp[3]&pp[4])|(pp[3]&pp[5])|(pp[4]&pp[5]);
    assign s0=pp[0]^pp[1]^pp[2]; assign c0=m0<<1;
    assign s1=pp[3]^pp[4]^pp[5]; assign c1=m1<<1;
    wire [16:0] m2=(s0&c0)|(s0&s1)|(c0&s1);
    wire [16:0] m3=(c1&pp[6])|(c1&pp[7])|(pp[6]&pp[7]);
    assign r0=s0^c0^s1; assign r1=m2<<1;
    assign r2=c1^pp[6]^pp[7]; assign r3=m3<<1;
    wire [3:0] frontend_overflow={m3[16],m2[16],m1[16],m0[16]};

    // Original HP encoding compressors, columns 4..7, with unused Err=0.
    // Map upper/middle/lower rows to z/y/x; do not change the HP truth table.
    // Fourth-row bits are not discarded: r3[4..6] are structural zeros,
    // and r3[7] enters the retained C7 path.
    wire [3:0] cp_s,cp_c;
    assign {cp_c[0],cp_s[0]}=encoding(r2[4],r1[4],r0[4],1'b0);
    assign {cp_c[1],cp_s[1]}=encoding(r2[5],r1[5],r0[5],1'b0);
    assign {cp_c[2],cp_s[2]}=encoding(r2[6],r1[6],r0[6],1'b0);
    assign {cp_c[3],cp_s[3]}=encoding(r2[7],r1[7],r0[7],1'b0);
    wire [3:0] hs,hc;
    LUT6_2 #(.INIT(64'hFFFCFCC03CC3C33C)) approx42_col8(.I0(1'b0),.I1(r0[8]),.I2(r1[8]),.I3(r2[8]),.I4(r3[8]),.I5(1'b1),.O5(hs[0]),.O6(hc[0]));
    assign {hc[1],hs[1]}=approx32(r0[9],r1[9],r2[9]);
    assign {hc[2],hs[2]}=approx32(r0[10],r1[10],r2[10]);
    assign {hc[3],hs[3]}=approx32(r0[11],r1[11],r2[11]);
    wire s12,c13;
    assign {c13,s12}=fa(r0[12],r1[12],r2[12]);
    // Retain C's sum-only carry skip at 7 and localized HA paths at 12/13.
    wire cpa7_sum=(r3[7]&(1'b0|~cp_c[2]))|(~r3[7]&(cp_c[2]^1'b0));
    wire ha12_sum,ha12_carry,ha13_sum,ha13_carry;
    assign {ha12_carry,ha12_sum}=ha(r3[12],hc[3]);
    assign {ha13_carry,ha13_sum}=ha(c13,r0[13]);
    // Supplementary CSA layer 0: no same-layer carry reuse.
    wire tail_s0_c9_n0_s, tail_s0_c9_n0_c;
    assign {tail_s0_c9_n0_c,tail_s0_c9_n0_s}=fa(hs[1],hc[0],r3[9]);
    wire tail_s0_c10_n0_s, tail_s0_c10_n0_c;
    assign {tail_s0_c10_n0_c,tail_s0_c10_n0_s}=fa(hs[2],hc[1],r3[10]);
    wire tail_s0_c11_n0_s, tail_s0_c11_n0_c;
    assign {tail_s0_c11_n0_c,tail_s0_c11_n0_s}=fa(hs[3],hc[2],r3[11]);
    wire tail_s0_c13_n0_s, tail_s0_c13_n0_c0, tail_s0_c13_n0_c1;
    assign {tail_s0_c13_n0_c1,tail_s0_c13_n0_c0,tail_s0_c13_n0_s}=exact42(ha13_sum,ha12_carry,r2[13],r3[13]);
    wire tail_s0_c14_n0_s, tail_s0_c14_n0_c;
    assign {tail_s0_c14_n0_c,tail_s0_c14_n0_s}=fa(ha13_carry,r2[14],r3[14]);
    // Supplementary CSA layer 1: no same-layer carry reuse.
    wire tail_s1_c12_n0_s, tail_s1_c12_n0_c;
    assign {tail_s1_c12_n0_c,tail_s1_c12_n0_s}=fa(tail_s0_c11_n0_c,s12,ha12_sum);
    wire tail_s1_c14_n0_s, tail_s1_c14_n0_c;
    assign {tail_s1_c14_n0_c,tail_s1_c14_n0_s}=fa(tail_s0_c13_n0_c0,tail_s0_c13_n0_c1,tail_s0_c14_n0_s);
    wire [16:0] final_row0={1'b0,tail_s1_c14_n0_c,tail_s1_c14_n0_s,tail_s1_c12_n0_c,tail_s1_c12_n0_s,tail_s0_c10_n0_c,tail_s0_c9_n0_c,tail_s0_c9_n0_s,hs[0],cp_s[3],cp_s[2],cp_s[1],cp_s[0],r0[3],r0[2],r0[1],r0[0]};
    wire [16:0] final_row1={1'b0,tail_s0_c14_n0_c,1'b0,tail_s0_c13_n0_s,1'b0,tail_s0_c11_n0_s,tail_s0_c10_n0_s,1'b0,cp_c[3],cpa7_sum,cp_c[1],cp_c[0],1'b0,r1[3],1'b0,1'b0,1'b0};
    wire [17:0] final_sum={1'b0,final_row0}+{1'b0,final_row1};
    assign p=final_sum[15:0]; // Sole output-width truncation; all internal carries retained.
endmodule
