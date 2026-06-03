`timescale 1ns / 1ps

module tb_img16;

  localparam int WIDTH = 768;
  localparam int HEIGHT = 512;
  localparam string INPUT_A_PATH = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image16/flower.txt";
  localparam string INPUT_B_PATH = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image16/wind.txt";
  localparam string OUTPUT_PATH  = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image16/approx_txt/img_hhhh.txt";

  logic [15:0] img_a [0:HEIGHT-1][0:WIDTH-1];
  logic [15:0] img_b [0:HEIGHT-1][0:WIDTH-1];
  logic [15:0] a_pixel;
  logic [15:0] b_pixel;
  logic [31:0] prod;

  int file_in_a;
  int file_in_b;
  int file_out;
  int status;

  multiplier16_hhhh uut (
    .A_multiplicand(a_pixel),
    .B_multiplier(b_pixel),
    .final_product(prod)
  );

  initial begin
    file_in_a = $fopen(INPUT_A_PATH, "r");
    file_in_b = $fopen(INPUT_B_PATH, "r");
    file_out = $fopen(OUTPUT_PATH, "w");

    if (file_in_a == 0 || file_in_b == 0 || file_out == 0) begin
      $error("Error opening files: A=%0s B=%0s OUT=%0s",
             INPUT_A_PATH, INPUT_B_PATH, OUTPUT_PATH);
      $finish;
    end

    for (int i = 0; i < HEIGHT; i++) begin
      for (int j = 0; j < WIDTH; j++) begin
        status = $fscanf(file_in_a, "%d", img_a[i][j]);
        if (status != 1) begin
          $error("Failed to read pixel from %0s at row=%0d col=%0d", INPUT_A_PATH, i, j);
          $finish;
        end
        status = $fscanf(file_in_b, "%d", img_b[i][j]);
        if (status != 1) begin
          $error("Failed to read pixel from %0s at row=%0d col=%0d", INPUT_B_PATH, i, j);
          $finish;
        end
      end
    end

    for (int i = 0; i < HEIGHT; i++) begin
      for (int j = 0; j < WIDTH; j++) begin
        a_pixel = img_a[i][j];
        b_pixel = img_b[i][j];
        #1;
        $fwrite(file_out, "%d ", prod);
      end
      $fwrite(file_out, "\n");
    end

    $fclose(file_in_a);
    $fclose(file_in_b);
    $fclose(file_out);
    $display("------------------------------Done!---------------------");
    $finish;
  end

endmodule
