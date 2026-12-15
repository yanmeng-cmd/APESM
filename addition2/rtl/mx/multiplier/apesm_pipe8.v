`timescale 1ns / 1ps

// Two-stage input/output register wrapper around the unsigned APESM core.
// Upstream arithmetic core is kept unchanged.
module apesm_pipe8 #(
    parameter USE_HP = 1
) (
    input  wire        i_clk,
    input  wire        rst_n,
    input  wire [7:0]  i_a,
    input  wire [7:0]  i_b,
    output reg  [15:0] o_p
);

    reg  [7:0]  r_a;
    reg  [7:0]  r_b;
    wire [15:0] w_comb_prod;

    // Stage 1: register the inputs.
    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            r_a <= 8'd0;
            r_b <= 8'd0;
        end else begin
            r_a <= i_a;
            r_b <= i_b;
        end
    end

    // Instantiate the unchanged APESM HP or LP combinational core.
    generate
        if (USE_HP != 0) begin : gen_hp
            top_multiplier8_hp u_apesm_hp (
                .A_multiplicand (r_a),
                .B_multiplier   (r_b),
                .final_product  (w_comb_prod)
            );
        end else begin : gen_lp
            top_multiplier8_lp u_apesm_lp (
                .A_multiplicand (r_a),
                .B_multiplier   (r_b),
                .final_product  (w_comb_prod)
            );
        end
    endgenerate

    // Stage 2: register the outputs.
    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            o_p <= 16'd0;
        end else begin
            o_p <= w_comb_prod;
        end
    end

endmodule

module apesm_pipe8_hp (
    input  wire        i_clk,
    input  wire        rst_n,
    input  wire [7:0]  i_a,
    input  wire [7:0]  i_b,
    output wire [15:0] o_p
);
    apesm_pipe8 #(.USE_HP(1)) u_hp (
        .i_clk (i_clk),
        .rst_n (rst_n),
        .i_a   (i_a),
        .i_b   (i_b),
        .o_p   (o_p)
    );
endmodule

module apesm_pipe8_lp (
    input  wire        i_clk,
    input  wire        rst_n,
    input  wire [7:0]  i_a,
    input  wire [7:0]  i_b,
    output wire [15:0] o_p
);
    apesm_pipe8 #(.USE_HP(0)) u_lp (
        .i_clk (i_clk),
        .rst_n (rst_n),
        .i_a   (i_a),
        .i_b   (i_b),
        .o_p   (o_p)
    );
endmodule

