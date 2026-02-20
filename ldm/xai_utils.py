import torch
import torch.nn.functional as F

class XAISupervisor:
    def __init__(self, device):
        self.device = device
        self._init_edge_kernels()

    def _init_edge_kernels(self):
        # Sobel kernels
        self.sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3).to(self.device)
        self.sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3).to(self.device)

    def get_unet_attention(self, current_image_estimate):
        """
        Mock or hook-based function to extract attention maps.
        Using magnitude of image features as proxy.
        """
        # shape: [B, 1, H, W]
        attention_proxy = torch.mean(torch.abs(current_image_estimate), dim=1, keepdim=True)
        # Normalize
        attention_proxy = (attention_proxy - attention_proxy.min()) / (attention_proxy.max() - attention_proxy.min() + 1e-8)
        return attention_proxy

    def extract_edges(self, image):
        b, c, h, w = image.shape
        image_reshaped = image.view(b * c, 1, h, w)
        
        edge_x = F.conv2d(image_reshaped, self.sobel_x, padding=1)
        edge_y = F.conv2d(image_reshaped, self.sobel_y, padding=1)
        
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)
        edge = edge.view(b, c, h, w)
        return torch.mean(edge, dim=1, keepdim=True)

    def compute_loss(self, current_image_estimate, mask, clean_background_image=None):
        """
        Calculates the XAI Supervisor loss.
        """
        loss = 0.0
        # Resize mask to match latent dimensions
        if mask.shape[-2:] != current_image_estimate.shape[-2:]:
            mask = F.interpolate(mask, size=current_image_estimate.shape[-2:], mode='nearest')
            
        background_mask = 1.0 - mask
        
        # 1. Background Separation Rule
        attention_map = self.get_unet_attention(current_image_estimate)
        background_loss = torch.mean(attention_map * background_mask)
        loss += background_loss * 10.0 
        
        # 2. Structural Integrity Rule
        if clean_background_image is not None:
            current_edges = self.extract_edges(current_image_estimate)
            clean_edges = self.extract_edges(clean_background_image)
            
            # Compare edges only in the background region
            valid_region = background_mask
            structure_loss = F.mse_loss(current_edges * valid_region, clean_edges * valid_region)
            loss += structure_loss * 5.0
            
        return loss

