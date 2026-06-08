import torch
import collections
import pdb

def insert_after_substring(s, sub, t):
    index = s.find(sub)
    if index == -1:
        raise ValueError(f"子串 '{sub}' 未在字符串中找到。")
    insert_pos = index + len(sub)
    end_pos = insert_pos + len(t)
    return s[:insert_pos] + t + s[end_pos:]

def convert(ckpt_path, new_ckpt_path):
    new_ckpt = {
        'state_dict':{}
    }
    new_state_dict = {}
    ckpt = torch.load(ckpt_path)['state_dict']

    for k, v in ckpt.items():
        if 'bbox_head' in k or 'roi_head' in k or 'rpn_head' in k or 'aux' in k or 'label_' in k or 'enc_output' in k:
            continue
        elif k.startswith('query_head.transformer.'):
            length = len('query_head.transformer.')
            new_k = k[length:]
            if new_k == 'query_embed.weight':
                new_k = 'query_embedding.weight'
            elif new_k == 'decoder.ref_point_head.2.weight':
                new_k = 'decoder.ref_point_head.layers.1.weight'
            elif new_k == 'decoder.ref_point_head.2.bias':
                new_k = 'decoder.ref_point_head.layers.1.bias'
            elif new_k == 'decoder.ref_point_head.0.weight':
                new_k = 'decoder.ref_point_head.layers.0.weight'
            elif new_k == 'decoder.ref_point_head.0.bias':
                new_k = 'decoder.ref_point_head.layers.0.bias'
            elif new_k == 'level_embeds':
                new_k = 'level_embed'
            elif 'encoder' in new_k or 'decoder' in new_k:
                if 'attentions' in new_k:
                    prefix = '.'.join(new_k.split('.')[:3])
                    if 'encoder' in new_k:
                        endfix = '.'.join(new_k.split('.')[-2:])
                        new_k = prefix + '.self_attn.' + endfix
                    else:
                        if 'in_proj' in new_k or 'out_proj' in new_k:
                            if 'in_proj' in new_k:
                                endfix = '.'.join(new_k.split('.')[-2:])
                            else:
                                endfix = '.'.join(new_k.split('.')[-3:])
                            new_k = prefix + '.self_attn.' + endfix
                        else:
                            endfix = '.'.join(new_k.split('.')[-2:])
                            new_k = prefix + '.cross_attn.' + endfix

                elif 'ffns' in new_k:
                    prefix = '.'.join(new_k.split('.')[:3])
                    if '0.0.' in new_k:
                        endfix = '.'.join(new_k.split('.')[-3:])
                    elif 'layers.1' in new_k:
                        endfix = '.'.join(new_k.split('.')[-2:])
                    new_k = prefix + '.ffn.layers.' + endfix

            new_state_dict[new_k] = v
        
        elif k.startswith('query_head.'):
            length = len('query_head.')
            new_k = 'bbox_head.' + k[length:]
            new_state_dict[new_k] = v
        
        elif k.startswith('backbone.layers.'):
            new_k = k
            if 'attn' in k:
                prefix = '.'.join(k.split('.')[:6])
                pre_len = len(prefix)
                endfix = k[pre_len:]
                new_k = prefix + '.w_msa' + endfix
            elif 'mlp' in k:
                prefix = '.'.join(k.split('.')[:5]) + '.'
                prefix_len = len(prefix)
                if 'fc1.weight' in k:
                    new_k = k[:prefix_len] + 'ffn.layers.0.0.weight'
                elif 'fc1.bias' in k:
                    new_k = k[:prefix_len] + 'ffn.layers.0.0.bias'
                elif 'fc2.weight' in k:
                    new_k = k[:prefix_len] + 'ffn.layers.1.weight'
                else:
                    new_k = k[:prefix_len] + 'ffn.layers.1.bias'
            
            prefix_len = len('backbone.layers.')
            new_k = 'backbone.stages.' + new_k[prefix_len:]
            new_state_dict[new_k] = v

        elif k.startswith('backbone.patch_embed.proj'):
            prefix = '.'.join(k.split('.')[:2])
            endfix = k.split('.')[-1]
            new_k = prefix + '.projection.' + endfix
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v

    new_ckpt['state_dict'] = new_state_dict
    
    torch.save(new_ckpt, new_ckpt_path)


if __name__ == '__main__':
    ckpt_path = './co_dino_5scale_swin_large_22e_o365.pth'
    new_ckpt_path = './dino_5scale_swin_large_22e_o365.pth'
    convert(ckpt_path, new_ckpt_path)
