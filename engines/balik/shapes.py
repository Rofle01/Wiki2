import torch

# Boyutlar
BOARD_ROWS = 4
BOARD_COLS = 6
BOARD_SIZE = BOARD_ROWS * BOARD_COLS
NUM_SHAPES = 6

# Şekillerin (y_offset, x_offset) koordinatları - EXAMPLE.txt baz alınarak güncellendi
# Referans noktası (0, 0) şeklin sol-üst matris köşesidir.
SHAPES_DEFS = [
    [(0, 0)],                                           # 0: 1x1 Blok ([[1]])
    [(0, 0), (0, 1), (1, 0), (1, 1)],                   # 1: 2x2 Kare ([[1,1], [1,1]])
    [(0, 0), (1, 0), (2, 0)],                           # 2: 1x3 Dikey ([[1], [1], [1]])
    [(0, 0), (1, 0), (1, 1)],                           # 3: L Şekli ([[1,0], [1,1]])
    [(0, 0), (0, 1), (1, 1)],                           # 4: Ters L Şekli ([[1,1], [0,1]])
    [(0, 0), (0, 1), (1, 1), (1, 2)],                   # 5: Z Şekli ([[1,1,0], [0,1,1]])
]

# Resmi Metin2 Wiki (Gameforge) renkleri ve matrisleri
SHAPES_MATRICES = [
    {"matrix": [[1]], "color": (249, 115, 22)},           # 0: 1x1 Turuncu (Jigsaw_piece6)
    {"matrix": [[1, 1], [1, 1]], "color": (6, 182, 212)}, # 1: 2x2 Turkuaz/Cyan (Jigsaw_piece3)
    {"matrix": [[1], [1], [1]], "color": (59, 130, 246)}, # 2: 1x3 Dikey Mavi (Jigsaw_piece4)
    {"matrix": [[1, 0], [1, 1]], "color": (34, 197, 94)}, # 3: L-Sekli Yesil (Jigsaw_piece1)
    {"matrix": [[1, 1], [0, 1]], "color": (234, 179, 8)}, # 4: Ters-L Sari (Jigsaw_piece2)
    {"matrix": [[1, 1, 0], [0, 1, 1]], "color": (239, 68, 68)}, # 5: Z-Sekli Kirmizi (Jigsaw_piece5)
]

# Balik Yapboz Sandigi Deluxe (2x3 = 6 karelik ozel joker parca, Jigsaw_piece_deluxe)
DELUXE_SHAPE_ID = 6
DELUXE_SHAPE_DEF = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
DELUXE_SHAPE_META = {
    "matrix": [[1, 1, 1], [1, 1, 1]],
    "color": (217, 70, 239),  # Magenta / Mor-Pembe
}

# Tek dogruluk kaynagi: Resmi Metin2 Wiki parca isimleri
SHAPE_NAMES = [
    "1x1 (Turuncu)",
    "2x2 Kare (Turkuaz)",
    "1x3 Dikey (Mavi)",
    "L-Sekli (Yesil)",
    "Ters-L (Sari)",
    "Z-Sekli (Kirmizi)",
    "Deluxe 2x3 (Magenta)",
]

ALL_SHAPES_DEFS = list(SHAPES_DEFS) + [DELUXE_SHAPE_DEF]

def rot180_bitmask_np(boards_u32):
    """Exact 180-degree rotation of 24-bit board masks (bit i <-> bit 23-i)."""
    import numpy as np
    b = boards_u32.astype(np.uint32)
    out = np.zeros_like(b)
    for i in range(BOARD_SIZE):
        out |= ((b >> i) & 1) << (BOARD_SIZE - 1 - i)
    return out

def get_shape_masks(device="cpu"):
    """
    Tüm şekillerin tüm hücrelere yerleştirilmesi durumundaki maskelerini önceden hesaplar.
    
    Dönüş değerleri:
    - shape_masks: (6, 24, 24) boyutunda tensor.
      shape_masks[s, i] -> s şeklinin i indeksine yerleştirildiğinde tahtada kapladığı alan.
    - valid_actions: (6, 24) boyutunda boolean tensor.
      valid_actions[s, i] -> s şeklinin i indeksine yerleştirilmesi tahta sınırları içinde mi?
    """
    shape_masks = torch.zeros((NUM_SHAPES, BOARD_SIZE, BOARD_SIZE), dtype=torch.int32, device=device)
    valid_actions = torch.zeros((NUM_SHAPES, BOARD_SIZE), dtype=torch.bool, device=device)
    
    for s_idx, shape in enumerate(SHAPES_DEFS):
        for i in range(BOARD_SIZE):
            y_base = i // BOARD_COLS
            x_base = i % BOARD_COLS
            
            is_valid = True
            mask = torch.zeros(BOARD_SIZE, dtype=torch.int32, device=device)
            
            for (dy, dx) in shape:
                y = y_base + dy
                x = x_base + dx
                
                if y >= BOARD_ROWS or x >= BOARD_COLS or y < 0 or x < 0:
                    is_valid = False
                    break
                
                idx = y * BOARD_COLS + x
                mask[idx] = 1
                
            if is_valid:
                valid_actions[s_idx, i] = True
                shape_masks[s_idx, i] = mask
                
    return shape_masks, valid_actions
