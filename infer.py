import torch
import torch.nn.functional as F


def greedy_decode(logits):
    # logits: seq_len, B, nclass
    probs = F.log_softmax(logits, dim=2)
    indices = probs.argmax(dim=2).transpose(0,1) # B, seq_len
    results = []
    for seq in indices:
        # collapse repeats and remove blanks(0)
        prev = None
        out = []
        for idx in seq.cpu().numpy().tolist():
            if idx!=prev and idx!=0:
                out.append(idx)
            prev = idx
        results.append(labels_to_text(out))
    return results


def predict_from_image(model, pil_image, device='cpu'):
    arr = np.array(pil_image.convert('L')).astype(np.float32)/255.0
    arr = 1.0 - arr
    img = Image.fromarray((arr*255).astype('uint8'))
    img = img.resize((max(32, int(img.size[0]*(32/img.size[1]))), 32), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(img).astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).to(device)
    logits = model(tensor)
    return greedy_decode(logits)