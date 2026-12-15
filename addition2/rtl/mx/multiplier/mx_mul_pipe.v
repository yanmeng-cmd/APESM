`timescale 1ns / 1ps

// Two-stage input/output register wrapper around the original MX FP8 multiplier.
// Upstream arithmetic core is kept unchanged.
module mx_mul_pipe #(
    parameter EXP_WIDTH = 4,
    parameter MAN_WIDTH = 3,
    parameter BIT_WIDTH = 1 + EXP_WIDTH + MAN_WIDTH
) (
    input  wire                 i_clk,
    input  wire                 rst_n,
    input  wire [BIT_WIDTH-1:0] i_a,
    input  wire [BIT_WIDTH-1:0] i_b,
    output reg  [15:0]          o_p
);

    reg  [BIT_WIDTH-1:0] r_a;
    reg  [BIT_WIDTH-1:0] r_b;
    wire [15:0]          w_comb_prod;

    // Stage 1: register the inputs.
    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            r_a <= {BIT_WIDTH{1'b0}};
            r_b <= {BIT_WIDTH{1'b0}};
        end else begin
            r_a <= i_a;
            r_b <= i_b;
        end
    end

    // Instantiate the original FP8 multiplier with enable asserted.
    fp8_multiplier #(
        .exp_width (EXP_WIDTH),
        .man_width (MAN_WIDTH)
    ) u_mx_mul (
        .enable       (1'b1),
        .data_in_left (r_a),
        .data_in_top  (r_b),
        .product      (w_comb_prod)
    );

    // Stage 2: register the outputs.
    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            o_p <= 16'd0;
        end else begin
            o_p <= w_comb_prod;
        end
    end

endmodule

