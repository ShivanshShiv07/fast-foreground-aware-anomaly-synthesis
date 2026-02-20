import torch
from torch.nn import functional as F

def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    if not isinstance(up, (list, tuple)):
        up = (up, up)
    if not isinstance(down, (list, tuple)):
        down = (down, down)
    if not isinstance(pad, (list, tuple)):
        pad = (pad, pad)
        
    up_x, up_y = up
    down_x, down_y = down
    pad_x0, pad_x1 = pad[0], pad[0]
    pad_y0, pad_y1 = pad[1], pad[1]
    
    # Adjust padding if provided as 4-tuple? 
    # The original code signature was pad=(0,0) -> (pad[0], pad[1], pad[0], pad[1]) in upfirdn2d wrapper
    # But checking original line 144: (pad[0], pad[1], pad[0], pad[1]) -> pad_x0...
    # Wait, original usage map:
    # pad[0] -> pad_x0 (and pad_x1?)
    # pad[1] -> pad_y0 (and pad_y1?)
    # Let's check original wrapper:
    # def upfirdn2d(..., pad=(0,0)):
    #     UpFirDn2d.apply(..., (pad[0], pad[1], pad[0], pad[1]))
    # And UpFirDn2d.forward unpacks pad to pad_x0, pad_x1, pad_y0, pad_y1.
    # So input pad=(px, py) maps to x0=px, x1=py, y0=px, y1=py?
    # NO: (pad[0], pad[1], pad[0], pad[1])
    # x0 = pad[0]
    # x1 = pad[1]
    # y0 = pad[0]
    # y1 = pad[1]
    # This implies pad argument is (pad_x, pad_y) maybe?
    # But usually it's (pad_h, pad_w).
    #
    # Let's preserve logic:
    pad_x0 = pad[0]
    pad_x1 = pad[1]
    pad_y0 = pad[0]
    pad_y1 = pad[1]
    
    return upfirdn2d_native_wrapper(input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1)


def upfirdn2d_native_wrapper(input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1):
    # Wrapper to handle reshaping as per original Forward
    batch, channel, in_h, in_w = input.shape
    input_reshaped = input.reshape(-1, in_h, in_w, 1)
    
    # Calculate output dims (simplified, relying on F.pad/conv logic in native)
    # Original used complex calculation to set ctx values.
    # We just call native.
    
    out = upfirdn2d_native(input_reshaped, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1)
    
    # Reshape back: (-1, minor, out_h, out_w) -> (batch, channel, out_h, out_w)
    # Native returns (N*C, 1, H, W) permuted to (N*C, 1, H, W)?
    # Line 184: out[:, ::down_y, ::down_x, :]  -> shape (N*C, out_h, out_w, 1)
    
    out_h = out.shape[1]
    out_w = out.shape[2]
    
    out = out.reshape(batch, channel, out_h, out_w)
    return out


def upfirdn2d_native(
        input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1
):
    _, in_h, in_w, minor = input.shape
    kernel_h, kernel_w = kernel.shape

    out = input.view(-1, in_h, 1, in_w, 1, minor)
    out = F.pad(out, [0, 0, 0, up_x - 1, 0, 0, 0, up_y - 1])
    out = out.view(-1, in_h * up_y, in_w * up_x, minor)

    out = F.pad(
        out, [0, 0, max(pad_x0, 0), max(pad_x1, 0), max(pad_y0, 0), max(pad_y1, 0)]
    )
    out = out[
          :,
          max(-pad_y0, 0): out.shape[1] - max(-pad_y1, 0),
          max(-pad_x0, 0): out.shape[2] - max(-pad_x1, 0),
          :,
          ]

    out = out.permute(0, 3, 1, 2)
    out = out.reshape(
        [-1, 1, in_h * up_y + pad_y0 + pad_y1, in_w * up_x + pad_x0 + pad_x1]
    )
    w = torch.flip(kernel, [0, 1]).view(1, 1, kernel_h, kernel_w)
    out = F.conv2d(out, w)
    out = out.reshape(
        -1,
        minor,
        in_h * up_y + pad_y0 + pad_y1 - kernel_h + 1,
        in_w * up_x + pad_x0 + pad_x1 - kernel_w + 1,
    )
    out = out.permute(0, 2, 3, 1)

    return out[:, ::down_y, ::down_x, :]
