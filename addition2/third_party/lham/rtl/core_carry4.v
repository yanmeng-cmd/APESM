// Boundary-index hypothesis plus lossless carry-spare mapping. NOT confirmed author RTL.
// Lossless mapping extension, not confirmed author mapping. No discarded low product.
// Independent, explicitly provisional LHAM reconstruction.
// Stage1 uses the printed Fig.8 INITs; later AAPs follow Eq.(8)/(10).
// POLICY=1: XOR in later stages; POLICY=2 is an unconfirmed OR extension.
// Neither policy is certified as the author's original approximate RTL.
module lham_stage1_reconstructed #(parameter integer NACC=4)(
 input [7:0] x,input y0,y1,output [9:0] p
);
localparam integer NAPP=8-2*NACC;
wire [7:0] cp,cg;
genvar j,k;
generate
 // p[0] is generated below by carry AND for approximate-prefix groups.
 for(j=0;j<4;j=j+1) begin:pairs
  if(j<4-NACC) begin:approx
   if(j==0) begin
    LUT6_2 #(.INIT(64'hE6AACC006AC06AC0)) lut(
     .I0(y0),.I1(y1),.I2(x[0]),.I3(x[1]),.I4(x[2]),.I5(1'b1),
     .O5(cp[0]),.O6(cp[1]));
   end else begin
    wire hi;
    if(j==3) assign hi=1'b0;
    else assign hi=x[2*j+2];
    LUT6_2 #(.INIT(64'hE6AACC00EAC0EAC0)) lut(
     .I0(y0),.I1(y1),.I2(x[2*j]),.I3(x[2*j+1]),.I4(hi),.I5(1'b1),
     .O5(cp[2*j]),.O6(cp[2*j+1]));
   end
   assign cg[2*j+:2]=2'b0;
  end else begin:accurate
   for(k=0;k<2;k=k+1) begin:cells
    localparam integer M=2*j+k;
    if(M==0) begin
     LUT6_2 #(.INIT(64'h6AC06AC0A0A0A0A0)) lut(
      .I0(y0),.I1(y1),.I2(x[0]),.I3(x[1]),.I4(1'b1),.I5(1'b1),
      .O5(p[0]),.O6(cp[0]));
     assign cg[0]=1'b0;
    end else begin
     wire hi;
     if(M==7) assign hi=1'b0;
     else assign hi=x[M+1];
     LUT6_2 #(.INIT(64'hE6AA4C0000008000)) lut(
      .I0(y0),.I1(y1),.I2(x[M-1]),.I3(x[M]),.I4(hi),.I5(1'b1),
      .O5(cg[M]),.O6(cp[M]));
    end
   end
  end
 end
 if(NAPP>0) assign p[NAPP:1]=cp[NAPP-1:0];
 if(NAPP==0) begin:original_full
  wire [7:0] o,co;
  carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) carry(
   .CI(1'b0),.CI_TOP(1'b0),.DI(cg),.S(cp),.O(o),.CO(co));
  assign p[8:1]=o;assign p[9]=co[7];
 end else begin:spare_carry
  wire [7:0] o,co;
  // Cell0: CO=y0?x0:0=x0&y0. Cell1 resets carry to zero.
  // Accurate suffix begins at cell2 and therefore has the original CI=0.
  carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) carry(
   .CI(x[0]),.CI_TOP(1'b0),.DI((cg>>NAPP)<<2),
   .S(((cp>>NAPP)<<2)|{7'b0,y0}),.O(o),.CO(co));
  assign p[0]=co[0];
  if(NACC>0) begin
   assign p[8:NAPP+1]=o[2*NACC+1:2];assign p[9]=co[2*NACC+1];
  end else assign p[9]=1'b0;
 end
endgenerate
endmodule

module lham_overlap_reconstructed #(parameter integer NACC=4,POLICY=1)(
 input [7:0] a,b,input physical_prev,output [7:0] s,output high_carry
);
localparam integer NAPP=8-2*NACC;
localparam [63:0] AAP_INIT=(POLICY==2)?64'hC0FFFFC0BEBEBEBE:64'hC03F3FC096969696;
wire [7:0] cp,cg;
wire cout;
genvar j,k;
generate
 for(j=0;j<4;j=j+1) begin:pairs
  if(j<4-NACC) begin:approx
   wire prev;
   if(j==0) assign prev=physical_prev;
   else assign prev=a[2*j-1];
   LUT6_2 #(.INIT(AAP_INIT)) lut(
    .I0(prev),.I1(b[2*j]),.I2(a[2*j]),.I3(b[2*j+1]),.I4(a[2*j+1]),.I5(1'b1),
    .O5(cp[2*j]),.O6(cp[2*j+1]));
   assign cg[2*j+:2]=2'b0;
  end else begin:accurate
   for(k=0;k<2;k=k+1) begin:cells
    localparam integer M=2*j+k;
    wire ap,bp;
    if(M==0) begin assign ap=0;assign bp=0;end
    else begin assign ap=a[M-1];assign bp=b[M-1];end
    LUT6_2 #(.INIT(64'h9666966660006000)) lut(
     .I0(a[M]),.I1(b[M]),.I2(ap),.I3(bp),.I4(1'b0),.I5(1'b1),
     .O5(cg[M]),.O6(cp[M]));
   end
  end
 end
 if(NAPP>0) assign s[NAPP-1:0]=cp[NAPP-1:0];
 if(NACC>0) begin:chain
  wire [7:0] o,co;
  carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) carry(
   .CI(1'b0),.CI_TOP(1'b0),.DI(cg>>NAPP),.S(cp>>NAPP),.O(o),.CO(co));
  assign s[7:NAPP]=o[2*NACC-1:0];
  assign cout=co[2*NACC-1];
 end else begin assign cout=0;end
endgenerate
assign high_carry=cout|(a[7]&b[7]);
endmodule

module lham_approx_primitives #(
 parameter integer C0=4,C1=4,C2=4,C3=4,C4=4,C5=4,C6=4,POLICY=1
)(input [7:0] x,y,output [15:0] p);
wire [9:0] r0,r1,r2,r3;
lham_stage1_reconstructed #(C0) a0(x,y[0],y[1],r0);
lham_stage1_reconstructed #(C1) a1(x,y[2],y[3],r1);
lham_stage1_reconstructed #(C2) a2(x,y[4],y[5],r2);
lham_stage1_reconstructed #(C3) a3(x,y[6],y[7],r3);
wire [7:0] s4,s5,s6,t4,t5,t6;
wire c4,c5,c6;
lham_overlap_reconstructed #(C4,POLICY) a4(r0[9:2],r1[7:0],r0[1],s4,c4);
lham_overlap_reconstructed #(C5,POLICY) a5(r2[9:2],r3[7:0],r2[1],s5,c5);
wire [7:0] u4,u5,u6;
carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) tail4(
 .CI(c4),.CI_TOP(1'b0),.DI(8'b0),.S({6'b0,r1[9:8]}),.O(t4),.CO(u4));
carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) tail5(
 .CI(c5),.CI_TOP(1'b0),.DI(8'b0),.S({6'b0,r3[9:8]}),.O(t5),.CO(u5));
wire [11:0] r4={t4[1:0],s4,r0[1:0]};
wire [11:0] r5={t5[1:0],s5,r2[1:0]};
lham_overlap_reconstructed #(C6,POLICY) a6(r4[11:4],r5[7:0],r4[3],s6,c6);
carry8_compat #(.CARRY_TYPE("SINGLE_CY8")) tail6(
 .CI(c6),.CI_TOP(1'b0),.DI(8'b0),.S({4'b0,r5[11:8]}),.O(t6),.CO(u6));
assign p={t6[3:0],s6,r4[3:0]};
endmodule
