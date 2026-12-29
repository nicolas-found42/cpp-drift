# 1995 Mazda RX-7 (FD3S Series 6): 200-image exterior reference corpus

This catalog documents the 200 verified exterior photographs of the **1995 Mazda RX-7 (FD3S Series 6)**
assembled to match the model year of the game's baked body wireframe (`game/car_mesh_data.hpp`,
sourced from a 1995 FD3S mesh) and used to diagnose, calibrate, and verify the front wheel-arch
clearance and pop-up headlight kinematics fixes.

The image files themselves are stored locally under `.afk/refs/1995-rx7/` (excluded from Git via
`.git/info/exclude`). Consistent with `docs/rx7-fd3s-reference-images.md`, this repository stores
only the source URLs, vehicle provenance, coverage metadata, and photogrammetric measurements —
never third-party image bytes.

## Collection & verification

- **Model year verification:** Every included vehicle is a VIN-confirmed **1995 Mazda RX-7**
  (11 USDM `JM1FD333*S0400***` chassis + 3 JDM 1995 Efini `FD3S*` chassis across 14 unique cars).
- **Sources:** 7 Cars & Bids 1995 RX-7 auctions and 7 Bring a Trailer stock 1995 RX-7 listings
  (fetched politely with rate limiting; 533 exterior candidates downloaded and manually triaged
  across 28 labeled contact sheets to exclude interior, engine bay, underbody, documents, and
  aftermarket widebody/non-stock body kits).
- **Deduplication & resolution:** 0 exact SHA-256 duplicates, 0 perceptual near-duplicates
  (`dHash <= 2`), minimum image dimensions `1365×972` px (up to `2080×2773` px).

## Source vehicles (14 unique 1995 FD3S cars)

| # | VIN / Chassis | Paint | Location | Source | Photos |
|---:|---|---|---|---|---:|
| 1 | `FD3S05227` | Silver | Larsen, WI 54947 | [Cars & Bids (36yxv5RB)](https://carsandbids.com/auctions/36yxv5RB/1995-mazda-fini-rx-7) | 15 |
| 2 | `FD3S304530` | Brilliant Black | San Diego, CA 92113 | [Cars & Bids (3yqLnP5M)](https://carsandbids.com/auctions/3yqLnP5M/1995-mazda-fini-rx-7-rz) | 17 |
| 3 | `FD3S305592` | Gray | Long Beach, CA 90802 | [Cars & Bids (9aA2lo7P)](https://carsandbids.com/auctions/9aA2lo7P/1995-mazda-fini-rx-7) | 16 |
| 4 | `JM1FD3330S0400052` | Silver Stone Metallic | Texas, USA | [Bring a Trailer (1995-mazda-rx-7-14)](https://bringatrailer.com/listing/1995-mazda-rx-7-14/) | 17 |
| 5 | `JM1FD3331S0400075` | Vintage Red | Sierra Vista, AZ 85635 | [Cars & Bids (3LM4JaMV)](https://carsandbids.com/auctions/3LM4JaMV/1995-mazda-rx-7) | 9 |
| 6 | `JM1FD3331S0400173` | Montego Blue | Great Falls, VA 22066 | [Cars & Bids (3za5xwA9)](https://carsandbids.com/auctions/3za5xwA9/1995-mazda-rx-7) | 9 |
| 7 | `JM1FD3333S0400529` | Silver | Portland, OR 97230 | [Cars & Bids (rbel1QXJ)](https://carsandbids.com/auctions/rbel1QXJ/1995-mazda-rx-7) | 26 |
| 8 | `JM1FD3334S0400149` | Brilliant Black | California, USA | [Bring a Trailer (1995-mazda-rx-7-us-can-9)](https://bringatrailer.com/listing/1995-mazda-rx-7-us-can-9/) | 8 |
| 9 | `JM1FD3334S0400300` | Chaste White | Arizona, USA | [Bring a Trailer (1995-mazda-rx-7-us-can-10)](https://bringatrailer.com/listing/1995-mazda-rx-7-us-can-10/) | 15 |
| 10 | `JM1FD3335S0400399` | Brilliant Black | Frisco, TX 75071 | [Cars & Bids (3qPb4ee9)](https://carsandbids.com/auctions/3qPb4ee9/1995-mazda-rx-7) | 26 |
| 11 | `JM1FD3336S0400203` | Montego Blue Metallic | California, USA | [Bring a Trailer (1995-mazda-rx-7-7)](https://bringatrailer.com/listing/1995-mazda-rx-7-7/) | 3 |
| 12 | `JM1FD3337S0400310` | Vintage Red | Oklahoma/Texas, USA | [Bring a Trailer (1995-mazda-rx-7-12)](https://bringatrailer.com/listing/1995-mazda-rx-7-12/) | 13 |
| 13 | `JM1FD3338S0400333` | Vintage Red | Ontario, Canada | [Bring a Trailer (1995-mazda-rx-7-11)](https://bringatrailer.com/listing/1995-mazda-rx-7-11/) | 11 |
| 14 | `JM1FD3339S0400454` | Vintage Red | Florida, USA | [Bring a Trailer (1995-mazda-rx-7-8)](https://bringatrailer.com/listing/1995-mazda-rx-7-8/) | 15 |

## Coverage breakdown

### By focus folder

| Folder | Count |
|---|---:|
| `03_angles_full` | 64 |
| `05_exterior_details` | 40 |
| `01_popups_up` | 38 |
| `02_front_wheel_fender` | 36 |
| `04_indoor_studio_dusk` | 22 |

### By lighting condition

| Lighting | Count |
|---|---:|
| `direct_sun` | 72 |
| `golden_hour` | 53 |
| `indoor_garage` | 21 |
| `studio` | 17 |
| `overcast_snow` | 13 |
| `overcast` | 12 |
| `shade` | 12 |

### By framing / zoom level

| Zoom | Count |
|---|---:|
| `mid` | 82 |
| `macro` | 69 |
| `tight` | 29 |
| `wide` | 20 |

### By exterior paint finish

| Paint | Count |
|---|---:|
| `Brilliant Black` | 51 |
| `Vintage Red` | 48 |
| `Silver` | 41 |
| `Silver Stone Metallic` | 17 |
| `Gray` | 16 |
| `Chaste White` | 15 |
| `Montego Blue` | 9 |
| `Montego Blue Metallic` | 3 |

### By camera angle

| Angle | Count |
|---|---:|
| `side_L` | 30 |
| `side_R` | 26 |
| `front_34_L` | 21 |
| `front` | 19 |
| `front_34_R` | 19 |
| `rear` | 13 |
| `rear_34_L` | 11 |
| `front_high` | 10 |
| `front_low` | 9 |
| `rear_34_R` | 5 |
| `front_34_L_low` | 3 |
| `rear_high` | 3 |
| `front_high_34_L` | 2 |
| `front_high_34_R` | 2 |
| `rear_high_34_L` | 2 |
| `front_low_oblique` | 2 |
| `rear_low_oblique` | 2 |
| `front_oblique_L` | 2 |
| `front_34_R_low` | 2 |
| `front_high_oblique` | 2 |
| `rear_34_R_low` | 2 |
| `rear_high_34_R` | 2 |
| `rear_low` | 2 |
| `top_down` | 2 |
| `side_low_R` | 1 |
| `rear_oblique_L` | 1 |
| `front_oblique_R` | 1 |
| `rear_34_L_low` | 1 |
| `side_high` | 1 |
| `top_34_L` | 1 |
| `rear_top` | 1 |

### By focused exterior part

| Part | Count |
|---|---:|
| `full_exterior` | 51 |
| `side_profile` | 25 |
| `front_wheel_arch` | 24 |
| `popups_raised` | 23 |
| `popups_raised_lit` | 20 |
| `front_wheel_steered` | 7 |
| `wheel_offset_tuck` | 5 |
| `side_mirror` | 4 |
| `front_bumper_mouth` | 3 |
| `nose_emblem` | 3 |
| `door_handle` | 3 |
| `popups_closed` | 2 |
| `fender_scoop_shutline` | 2 |
| `fender_scoop` | 2 |
| `rear_hatch_glass` | 2 |
| `fuel_door` | 2 |
| `rear_wheel_arch` | 2 |
| `taillights` | 2 |
| `taillights_kouki` | 2 |
| `rear_deck_wing` | 1 |
| `taillights_lit` | 1 |
| `rear_bumper_exhaust` | 1 |
| `front_bumper_lamp` | 1 |
| `front_bumper_lip` | 1 |
| `door_shutline` | 1 |
| `cowl_wipers` | 1 |
| `cowl_grille` | 1 |
| `apillar_hood_seam` | 1 |
| `side_glass` | 1 |
| `double_bubble_roof` | 1 |
| `roof_top` | 1 |
| `rear_spoiler` | 1 |
| `reverse_lamp` | 1 |
| `exhaust` | 1 |
| `rear_badges` | 1 |

## Photogrammetric findings & calibration

Measurements were taken from near-orthographic 1995 stock profiles (`rx7_95_036`, `rx7_95_077`,
`rx7_95_100`, `rx7_95_119`) calibrated against the FD3S `2425 mm` wheelbase, plus close-ups of
raised pop-up headlamps (`rx7_95_002`, `rx7_95_013`, `rx7_95_029`, `rx7_95_030`, `rx7_95_038`) and
front wheel/fender tuck (`rx7_95_039`, `rx7_95_041`, `rx7_95_054`).

1. **Pop-up headlight kinematics (eliminating floating headlamps):**
   - On a 1995 FD3S, the raised headlight pod does **not** pivot around its top-rear painted skin
     edge (`x = 1.5172, y = 0.6743`). Pivoting there lifted the lower black bezel and triangular
     side cheeks `80–102 mm` into mid-air above the sloping fender cutout and pitched the lid
     `+178 mm` above the rear seam (`~44°` upward sail).
   - Real 1995 side profiles (`rx7_95_036`, `rx7_95_029`) show the raised lid angled **`+25°` to
     `+26.6°`** above horizontal (`~48°–49°` rotation from the `-23.4°` closed lid slope), placing
     the front brow **`~57–60 mm`** above the front fender arch crest, with the lower matte-black
     bezel flange and body-colored side cheeks seated flush into the fixed fender pocket and zero
     air gap beneath the housing.
   - Re-centering `kPod` onto an internal bucket pivot (`kHeadlightHingeX/Y/Z` in `game/meshgen.hpp`)
     and matching `kHeadlampLensCenter` in `car_shape_shader_constants()` keeps the closed lid
     bit-for-bit flush with the donor nose while seating the raised bezel and cheeks cleanly across
     the entire `0 → kHeadlightOpenRad` swing.

2. **Front & rear wheel-arch clearance (eliminating fender clipping):**
   - The baked 1995 wireframe sat `38–39 mm` lower than stock 1995 factory ride height (`1.191 m`
     roof vs `1.230 m` spec; front arch lip at `y = 0.626 m`, `14 mm` below the `0.640 m` top of a
     `0.320 m` tire). Combined with a wide visual half-track (`0.730 m`, `235 mm` front tire putting
     the outer sidewall just `3.5 mm` inside the `0.851 m` rolled fender lip) and excessive cosmetic
     body roll/pitch (`±4.0°` / `±2.86°`), front tires penetrated the painted fender up to `48.4 mm`
     at static full lock (`0.72 rad`) and `72.6 mm` under combined cornering roll + brake dive.
   - Stock 1995 profiles (`rx7_95_077`, `rx7_95_100`, `rx7_95_119`) measure front arch top at
     `657–676 mm`, tire outer diameter `620–633 mm` (`r ≈ 311–316 mm`), arch gap `38–43 mm`, stock
     front tire width `225 mm`, and noticeable fender-lip tuck (`rx7_95_041`).
   - Applying `kCarRideHeightOffset = 0.038 m` in `gfx::car_body_transform()` (preserving `physics/`
     and car-local `fd3s_car_ao` / lamp shaders), calibrating visual wheels to `r = 0.314 m`,
     `225 mm` front / `245 mm` rear staggered widths, `0.702 m` front / `0.715 m` rear visual
     half-tracks, and stiff FD3S visual roll/pitch limits (`±0.030 rad` / `±0.022 rad`) eliminates
     all fender clipping across full `±0.72 rad` steering lock and simultaneous peak roll + dive.

## Full 200-image catalog

| ID | Local path | VIN | Paint | Resolution | Angle | Lighting | Zoom | Part | Source image |
|---|---|---|---|---|---|---|---|---|---|
| `rx7_95_001` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_001.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_34_L` | `direct_sun` | `tight` | `popups_raised` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099780fcd2081995_mazda_rx-7_1569099779f98764dac521a9fb-f9bd-4820-9378-fdf938332a75-ZLnNcC.jpg) |
| `rx7_95_002` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_002.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_34_L` | `direct_sun` | `macro` | `popups_raised` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099773fcd2081995_mazda_rx-7_15690997728495d565ef681f3fa20-8dcd-47dd-9d4a-b7d653a2b58b-YMMKEz.jpg) |
| `rx7_95_003` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_003.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front` | `direct_sun` | `mid` | `popups_raised` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099787f66e7dff9f98764da1995_mazda_rx-7_1569099786fcd208016d6454-7054-47f9-9b3b-49867bc77985-mgWxDD.jpg) |
| `rx7_95_004` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_004.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1359 | `front` | `indoor_garage` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_1601869173b69ac20ext-front-3-scaled.jpg) |
| `rx7_95_005` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_005.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1608 | `front_high` | `indoor_garage` | `mid` | `popups_raised` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_160186884869ac20f6ext-front-2-scaled.jpg) |
| `rx7_95_006` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_006.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_34_L` | `indoor_garage` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_16153279449545b9d9d63b2b35ext-front-lights-on-scaled.jpg) |
| `rx7_95_007` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_007.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front` | `overcast` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_160073154187f2f2IMG_20200921_155712-scaled.jpg) |
| `rx7_95_008` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_008.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front_high` | `overcast` | `tight` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_16007315462199c4f05887f2f2IMG_20200921_155655-scaled.jpg) |
| `rx7_95_009` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_009.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front_34_R` | `overcast` | `macro` | `popups_closed` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_160073141078b73d901IMG_20200921_160651-scaled.jpg) |
| `rx7_95_010` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_010.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1536 | `front` | `indoor_garage` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_1619302831739806c45d98c3IMG_3118-scaled.jpg) |
| `rx7_95_011` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_011.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `front_low` | `indoor_garage` | `tight` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_1620874184fd7a48654533d14dIMG_3133.jpg) |
| `rx7_95_012` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_012.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front` | `direct_sun` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_66ba5b51-c4aa-4d1e-8880-09e096885d6b-TnjACc-39427-39428-scaled.jpg) |
| `rx7_95_013` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_013.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front` | `direct_sun` | `macro` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_c2a386de-2333-4a39-b110-7c1b8972f5f1-N1MNpl-39449-39450-scaled.jpg) |
| `rx7_95_014` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_014.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front` | `direct_sun` | `macro` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_8a0eecc4-2dd4-4185-8839-8826730cb020-7TBHv0-39452-39452-scaled.jpg) |
| `rx7_95_015` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_015.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `front_34_L` | `shade` | `mid` | `popups_raised` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0019-15020-scaled.jpg) |
| `rx7_95_016` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_016.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `front_high` | `shade` | `mid` | `popups_raised_lit` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0115-16530-scaled.jpg) |
| `rx7_95_017` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_017.jpg` | `FD3S05227` | Silver | 2080×1386 | `front` | `overcast_snow` | `tight` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/ee7f173e46ec801a48d1673c50f9cebaa1bf2854/photos/exterior/rGqnzpZj-rUjKl3x/edit/H0evE.jpg?t=176532031471) |
| `rx7_95_018` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_018.jpg` | `FD3S05227` | Silver | 2080×1560 | `front_high` | `overcast_snow` | `mid` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-Rp2-7vi.jpeg?t=176495259773) |
| `rx7_95_019` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_019.jpg` | `FD3S05227` | Silver | 2080×1370 | `front_34_R` | `overcast_snow` | `mid` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-o3Byhap.jpg?t=176495099852) |
| `rx7_95_020` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_020.jpg` | `FD3S05227` | Silver | 2080×1560 | `front_34_L` | `overcast_snow` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-rPL6g7T.jpeg?t=176495259773) |
| `rx7_95_021` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_021.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front` | `golden_hour` | `mid` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-bmKgjGm.jpg?t=176400907412) |
| `rx7_95_022` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_022.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_low` | `golden_hour` | `mid` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-P0Ry4RO.jpg?t=176400907412) |
| `rx7_95_023` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_023.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_high_34_L` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-Z6KxI-M.jpg?t=176400907412) |
| `rx7_95_024` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_024.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_low_R` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-YvBBaTi.jpg?t=176400907412) |
| `rx7_95_025` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_025.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_high` | `golden_hour` | `tight` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-fD7yAcc.jpg?t=176400907412) |
| `rx7_95_026` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_026.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front` | `golden_hour` | `macro` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-vY57cd_.jpg?t=176400907412) |
| `rx7_95_027` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_027.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front` | `golden_hour` | `macro` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-KmAGHE6.jpg?t=176400907412) |
| `rx7_95_028` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_028.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1386 | `side_R` | `direct_sun` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/da6e8a1d4896127a9d2adf83461993b45339474c/photos/rj4gdDEw-FstWQCpRS7-(edit).jpg?t=172287018238) |
| `rx7_95_029` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_029.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_R` | `direct_sun` | `tight` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-IgLgM1wPo.jpg?t=172257987345) |
| `rx7_95_030` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_030.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front` | `direct_sun` | `macro` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-4s4axd1ERD.jpg?t=172257997452) |
| `rx7_95_031` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_031.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front` | `direct_sun` | `macro` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-hehYj3qwU-.jpg?t=172257997472) |
| `rx7_95_032` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_032.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_34_L` | `direct_sun` | `macro` | `popups_closed` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-WxP7xRrR6m.jpg?t=172257997103) |
| `rx7_95_033` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_033.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_high_34_R` | `direct_sun` | `tight` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-3_gOrogrtI.jpg?t=172257997058) |
| `rx7_95_034` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_034.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `rear_high_34_L` | `direct_sun` | `tight` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-B6ptR8Yi9b.jpg?t=172257985858) |
| `rx7_95_035` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_035.jpg` | `FD3S305592` | Gray | 2080×1390 | `side_L` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-F5LzspV2Wz.jpg?t=173211379557) |
| `rx7_95_036` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_036.jpg` | `FD3S305592` | Gray | 2080×1389 | `side_R` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-i4tXqWF-CL.jpg?t=173211377455) |
| `rx7_95_037` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_037.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_34_R` | `golden_hour` | `macro` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-LS2LwocC3qC.jpg?t=173211381379) |
| `rx7_95_038` | `.afk/refs/1995-rx7/01_popups_up/rx7_95_038.jpg` | `FD3S304530` | Brilliant Black | 2080×1235 | `front` | `studio` | `mid` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-517eefBYtNB.jpg?t=168201047310) |
| `rx7_95_039` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_039.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `side_L` | `studio` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-AJyF1B5RTb.jpg?t=168201055927) |
| `rx7_95_040` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_040.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `side_R` | `studio` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-MndO2go5fl.jpg?t=168201056022) |
| `rx7_95_041` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_041.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `front_low_oblique` | `studio` | `macro` | `wheel_offset_tuck` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-5ZkdSTyGle.jpg?t=168201056185) |
| `rx7_95_042` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_042.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `rear_low_oblique` | `studio` | `macro` | `wheel_offset_tuck` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-JYDca3JdhJ.jpg?t=168201055899) |
| `rx7_95_043` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_043.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `front_34_L` | `studio` | `tight` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-lOZgqnM5N-o.jpg?t=168201047019) |
| `rx7_95_044` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_044.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1560 | `side_L` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8b1e9ce5667270faffadc10cac83a0ec17715abe/photos/3qNgMQPN-b-fogDz.jpeg?t=177551084341) |
| `rx7_95_045` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_045.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1560 | `side_R` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8b1e9ce5667270faffadc10cac83a0ec17715abe/photos/3qNgMQPN-90iYlOP.jpeg?t=177551084341) |
| `rx7_95_046` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_046.jpg` | `FD3S05227` | Silver | 2080×1560 | `side_L` | `indoor_garage` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/rGqnzpZj-mpWg_z8.jpeg?t=176531519474) |
| `rx7_95_047` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_047.jpg` | `FD3S05227` | Silver | 2080×1560 | `side_R` | `indoor_garage` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/rGqnzpZj-EW0skb2.jpeg?t=176531519474) |
| `rx7_95_048` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_048.jpg` | `FD3S05227` | Silver | 2080×2773 | `front_oblique_L` | `overcast_snow` | `tight` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-bP0a7y0.jpeg?t=176495259773) |
| `rx7_95_049` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_049.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_34_R_low` | `golden_hour` | `tight` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-ntKY-Zu.jpg?t=176400907412) |
| `rx7_95_050` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_050.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_high_oblique` | `golden_hour` | `macro` | `wheel_offset_tuck` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-J85JXkx.jpg?t=176400907412) |
| `rx7_95_051` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_051.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_L` | `golden_hour` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-qQ1Q5w4.jpg?t=176400907412) |
| `rx7_95_052` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_052.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_R` | `golden_hour` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-Vmh04ba.jpg?t=176400907412) |
| `rx7_95_053` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_053.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_34_L` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-sReP65Vl7f.jpg?t=172257997081) |
| `rx7_95_054` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_054.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_34_R` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-4tTkuhNWFc.jpg?t=172257996754) |
| `rx7_95_055` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_055.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `rear_34_R_low` | `direct_sun` | `tight` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-h87Sb0UXgQ.jpg?t=172257993656) |
| `rx7_95_056` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_056.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_L` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-U7bRW8gGfP.jpg?t=172257990238) |
| `rx7_95_057` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_057.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_R` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-heFrrx015N.jpg?t=172257987027) |
| `rx7_95_058` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_058.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `rear_oblique_L` | `direct_sun` | `macro` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-H37xcYHney.jpg?t=172257992464) |
| `rx7_95_059` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_059.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_oblique_R` | `golden_hour` | `tight` | `wheel_offset_tuck` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-aGc9SEBpVKI.jpg?t=173211381699) |
| `rx7_95_060` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_060.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_34_R` | `golden_hour` | `tight` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-zTW_kNUbvEn.jpg?t=173211381239) |
| `rx7_95_061` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_061.jpg` | `FD3S305592` | Gray | 2080×1390 | `side_R` | `golden_hour` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-nyHAez8HrRm.jpg?t=173211383028) |
| `rx7_95_062` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_062.jpg` | `FD3S305592` | Gray | 2080×1390 | `rear_low_oblique` | `golden_hour` | `macro` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-zeOm6YEYGZi.jpg?t=173211382569) |
| `rx7_95_063` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_063.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_low_oblique` | `golden_hour` | `macro` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/9QYeeBdY-Ls4U3yK4K.jpg?t=173274414753) |
| `rx7_95_064` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_064.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1300 | `front_high_oblique` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/f19975f427316ab25c9ca0819101590898f929b3/photos/application/s-L9Mp9HB.jpg?t=174890461447) |
| `rx7_95_065` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_065.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1300 | `front_34_R` | `direct_sun` | `tight` | `front_wheel_steered` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/f19975f427316ab25c9ca0819101590898f929b3/photos/application/s-ruqWNe0.jpg?t=174890461476) |
| `rx7_95_066` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_066.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1300 | `side_L` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/f19975f427316ab25c9ca0819101590898f929b3/photos/application/s-17x1nhR.jpg?t=174890468030) |
| `rx7_95_067` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_067.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_34_R_low` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099518f9f98764da1995_mazda_rx-7_15690995177dff9f98764dae96ddea7-2cfc-4d72-adaa-05850a3541ec-PtUwmx.jpg) |
| `rx7_95_068` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_068.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `rear_34_R_low` | `direct_sun` | `tight` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099532d565ef66e7dff9f1995_mazda_rx-7_156909953165ef66e7dff9f98767511b31a-f579-4bf6-af21-524370445da9-S35JQO.jpg) |
| `rx7_95_069` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_069.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_oblique_L` | `indoor_garage` | `macro` | `wheel_offset_tuck` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_16018688234b9545b9d9d63b2b35ext-ding-front-right-corner-1-scaled.jpg) |
| `rx7_95_070` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_070.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `front_34_L_low` | `indoor_garage` | `tight` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_1619901457a676739806P1070727-scaled.jpg) |
| `rx7_95_071` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_071.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `front_34_L` | `indoor_garage` | `tight` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_161990146274a67673P1070726-scaled.jpg) |
| `rx7_95_072` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_072.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `side_L` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_801e60f4-8e4b-4f06-a487-79515c494817-zYLmwJ-39494-39494-scaled.jpg) |
| `rx7_95_073` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_073.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `side_R` | `direct_sun` | `macro` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_6e957b91-b0fc-42ea-9cca-157c8aa8519e-U1RiZQ-39496-39497-scaled.jpg) |
| `rx7_95_074` | `.afk/refs/1995-rx7/02_front_wheel_fender/rx7_95_074.jpg` | `JM1FD3336S0400203` | Montego Blue Metallic | 2048×1151 | `side_L` | `overcast` | `macro` | `front_wheel_arch` | [image](https://bringatrailer.com/wp-content/uploads/2019/01/1995_mazda_rx-7_1549402821ef206a67de927e77920190205_111518_ltfrontwheel_notcropped.jpg) |
| `rx7_95_075` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_075.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1387 | `front_34_R` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8e6341e27a680ffab7d98e42bef83b0dd1b0fb94/photos/3qNgMQPN-emJIfUd/edit/qPmXS.jpg?t=177553742065) |
| `rx7_95_076` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_076.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1386 | `front` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8e6341e27a680ffab7d98e42bef83b0dd1b0fb94/photos/3qNgMQPN-QKAWwbt/edit/t_wXV.jpg?t=177553744051) |
| `rx7_95_077` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_077.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1386 | `side_L` | `direct_sun` | `mid` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8e6341e27a680ffab7d98e42bef83b0dd1b0fb94/photos/3qNgMQPN-Oi2fFOC/edit/Pwytg.jpg?t=177553747547) |
| `rx7_95_078` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_078.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1386 | `rear_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8e6341e27a680ffab7d98e42bef83b0dd1b0fb94/photos/application/s-iNiR30t/edit/uiAN2.jpg?t=177553750727) |
| `rx7_95_079` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_079.jpg` | `JM1FD3331S0400075` | Vintage Red | 1779×1186 | `rear` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8e6341e27a680ffab7d98e42bef83b0dd1b0fb94/photos/exterior/3qNgMQPN-T7JNu0u/edit/20dCF.jpg?t=177553752862) |
| `rx7_95_080` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_080.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1560 | `side_R` | `direct_sun` | `mid` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8b1e9ce5667270faffadc10cac83a0ec17715abe/photos/exterior/3qNgMQPN-_4PB8oI.jpeg?t=177497180641) |
| `rx7_95_081` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_081.jpg` | `JM1FD3331S0400075` | Vintage Red | 2080×1560 | `front_34_L` | `shade` | `wide` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/8b1e9ce5667270faffadc10cac83a0ec17715abe/photos/application/s-OEhojH2.jpeg?t=176135449002) |
| `rx7_95_082` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_082.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front_high_34_L` | `direct_sun` | `wide` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1600194916ef66e7dff9f98764daIMG_20200410_131756-scaled.jpg) |
| `rx7_95_083` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_083.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `side_L` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1600194865208495d56IMG_20200410_124840-scaled.jpg) |
| `rx7_95_084` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_084.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front_34_R` | `overcast` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_16007314596282199c4f05887f2fIMG_20200921_160228-scaled.jpg) |
| `rx7_95_085` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_085.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `side_L` | `overcast` | `wide` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_16007318759a878bIMG_20200921_154410-scaled.jpg) |
| `rx7_95_086` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_086.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `rear` | `overcast` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_160073185882199c4f05887f2f2IMG_20200921_154505-scaled.jpg) |
| `rx7_95_087` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_087.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `rear_high_34_R` | `overcast` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_160073147778b73d901IMG_20200921_160047-scaled.jpg) |
| `rx7_95_088` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_088.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `side_R` | `overcast` | `wide` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_16007318129016282199c4f05IMG_20200921_154848-scaled.jpg) |
| `rx7_95_089` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_089.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099458f66e7dff9f98764da1995_mazda_rx-7_1569099457f66e7dff9f98764da725a449c-0982-4ba1-99d1-67caaefe1bd3-y4dXaD.jpg) |
| `rx7_95_090` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_090.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `side_L` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099465f9f98764da1995_mazda_rx-7_1569099464ef66e7dff9f98764dad81f85ec-50da-414d-9f75-ce7df7f2d390-f6jVf9.jpg) |
| `rx7_95_091` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_091.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `rear_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099472495d565ef66e1995_mazda_rx-7_1569099471e7dff9f98764dadab27306-be21-4454-ab2b-c4db8ece9c05-Stfsjp.jpg) |
| `rx7_95_092` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_092.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `side_R` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099485cd208491995_mazda_rx-7_1569099484cd20849a8c61859-94ec-4edc-956f-2e519f9abffd-foRBgV.jpg) |
| `rx7_95_093` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_093.jpg` | `JM1FD3339S0400454` | Vintage Red | 1812×1207 | `front_34_R` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099492cfcd21995_mazda_rx-7_156909949195d565ef66e7d04d2b4df-ae07-4ac1-abee-70a100c57344-9qUxbg-e1569454134412.jpg) |
| `rx7_95_094` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_094.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_low` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_156909951165ef66e7dff9f98761995_mazda_rx-7_1569099511f66e7dff9f98764da80fd6ada-eabf-452f-b8b3-90e34b4daa46-cwMxLw.jpg) |
| `rx7_95_095` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_095.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1366 | `front_34_L` | `golden_hour` | `wide` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/16018561436e7dff9f98764daext-lake-left-1-scaled.jpg) |
| `rx7_95_096` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_096.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1366 | `side_L` | `golden_hour` | `wide` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1601856158f98764daext-lake-left-2-scaled.jpg) |
| `rx7_95_097` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_097.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1367 | `rear` | `golden_hour` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/16018561799f98764daext-lake-rear-1-scaled.jpg) |
| `rx7_95_098` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_098.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1366 | `side_R` | `golden_hour` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_1614102620b9d9d63b2b35ext-lake-right-2-scaled.jpg) |
| `rx7_95_099` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_099.jpg` | `FD3S05227` | Silver | 2080×1387 | `front_34_R` | `overcast_snow` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9004500a220bf3a3d455d15ee052cf8c332606f8/photos/rGqnzpZj-9RfwGS1/edit/hM2hW.jpg?t=176535876413) |
| `rx7_95_100` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_100.jpg` | `FD3S05227` | Silver | 2080×1386 | `side_L` | `overcast_snow` | `mid` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/ee7f173e46ec801a48d1673c50f9cebaa1bf2854/photos/rGqnzpZj-5PvJnK1/edit/apGJC.jpg?t=176532033786) |
| `rx7_95_101` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_101.jpg` | `FD3S05227` | Silver | 2080×1386 | `rear_34_R` | `overcast_snow` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/ee7f173e46ec801a48d1673c50f9cebaa1bf2854/photos/rGqnzpZj-YEBIHq2/edit/sEYtl.jpg?t=176532056427) |
| `rx7_95_102` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_102.jpg` | `FD3S05227` | Silver | 2080×1387 | `rear` | `overcast_snow` | `tight` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/ee7f173e46ec801a48d1673c50f9cebaa1bf2854/photos/exterior/rGqnzpZj-pvwgp7v/edit/6VqrL.jpg?t=176532040872) |
| `rx7_95_103` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_103.jpg` | `FD3S05227` | Silver | 2080×1560 | `rear_high` | `overcast_snow` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-WOKK3Sk.jpeg?t=176495259773) |
| `rx7_95_104` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_104.jpg` | `FD3S05227` | Silver | 2080×1521 | `side_R` | `overcast_snow` | `wide` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/rGqnzpZj-_bhMV1I.jpg?t=176495834278) |
| `rx7_95_105` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_105.jpg` | `JM1FD3333S0400529` | Silver | 2080×1386 | `front_34_R` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/438ad923cef6d8239e95d61e7d6849486bae11d9/photos/exterior/9nmGmyRJ-yYaz5-z/edit/4kd2G.jpg?t=176530380029) |
| `rx7_95_106` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_106.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_R` | `golden_hour` | `wide` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-yWZz0yW.jpg?t=176400907412) |
| `rx7_95_107` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_107.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `rear_34_R` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-5erXrvX.jpg?t=176400907412) |
| `rx7_95_108` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_108.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `rear` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-ZslF1HQ.jpg?t=176400907412) |
| `rx7_95_109` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_109.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_low` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-f6_JpyS.jpg?t=176400907412) |
| `rx7_95_110` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_110.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_L` | `golden_hour` | `wide` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-nVeNouW.jpg?t=176400907412) |
| `rx7_95_111` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_111.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `front_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/16189649465d98c3ccc41357dP1070684-scaled.jpg) |
| `rx7_95_112` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_112.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_L` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/16189648708c3ccc41357dP1070703-scaled.jpg) |
| `rx7_95_113` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_113.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `rear_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1618964831d98c3ccc41357dP1070705-scaled.jpg) |
| `rx7_95_114` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_114.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 1365×2048 | `rear_high` | `shade` | `wide` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1618964806c3ccc41357dP1070690-scaled.jpg) |
| `rx7_95_115` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_115.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_R` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1618964857806c45d98c3ccc413P1070706-scaled.jpg) |
| `rx7_95_116` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_116.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 1365×1404 | `front_high` | `shade` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_1620874224558ebP1070695.jpg) |
| `rx7_95_117` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_117.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_bb95694b-dff0-4e21-bd5e-9a5ec2e2404d-DIHArd-39446-39447-scaled.jpg) |
| `rx7_95_118` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_118.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front_34_R` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_b4dd19b2-aa88-430a-8117-235aba40091e-JNNgAt-39430-39430-scaled.jpg) |
| `rx7_95_119` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_119.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `side_R` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_9ab19f8f-8140-4c48-bc31-6ccab49137b7-9YtcaT-39432-39433-scaled.jpg) |
| `rx7_95_120` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_120.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `rear_34_R` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_0b42d4ca-9a9d-470d-9784-e2422e1f94c4-7cQDhi-39435-39436-scaled.jpg) |
| `rx7_95_121` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_121.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `rear` | `direct_sun` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_cfb05cb2-73d9-4bc4-815e-98593b5a440f-h8Io2Z-39438-39439-scaled.jpg) |
| `rx7_95_122` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_122.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `side_L` | `direct_sun` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_98286182-767a-461e-a090-562adecd23bc-1QsOfG-39443-39444-scaled.jpg) |
| `rx7_95_123` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_123.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `front_34_L` | `shade` | `wide` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0028-15190-scaled.jpg) |
| `rx7_95_124` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_124.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `front_low` | `shade` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0060-15728-scaled.jpg) |
| `rx7_95_125` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_125.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `side_R` | `golden_hour` | `wide` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0005-14745-scaled.jpg) |
| `rx7_95_126` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_126.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `side_R` | `shade` | `wide` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0018-15004-scaled.jpg) |
| `rx7_95_127` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_127.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `rear_high` | `shade` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0011-14864-scaled.jpg) |
| `rx7_95_128` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_128.jpg` | `JM1FD3334S0400149` | Brilliant Black | 2048×1365 | `rear` | `shade` | `mid` | `full_exterior` | [image](https://bringatrailer.com/wp-content/uploads/2025/12/1995_mazda_rx-7-uscan_96_Mazada-RX7_0077-15942-scaled.jpg) |
| `rx7_95_129` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_129.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1386 | `front_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/da6e8a1d4896127a9d2adf83461993b45339474c/photos/rj4gdDEw-DeWyvRiMF5-(edit).jpg?t=172287008285) |
| `rx7_95_130` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_130.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1386 | `rear_34_L` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/da6e8a1d4896127a9d2adf83461993b45339474c/photos/rj4gdDEw-BvtE7-1tqI-(edit).jpg?t=172287022107) |
| `rx7_95_131` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_131.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1386 | `rear` | `direct_sun` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/da6e8a1d4896127a9d2adf83461993b45339474c/photos/rj4gdDEw-m3wFxmuQjI-(edit).jpg?t=172287011575) |
| `rx7_95_132` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_132.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_L` | `direct_sun` | `wide` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-IcwRQloNR8.jpg?t=172257989362) |
| `rx7_95_133` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_133.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1386 | `front_34_L` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c7387fa5557775cb743f87fc02d6cb831afb20b2/photos/application/s-3s0cysX/edit/Xh94p.jpg?t=175038124522) |
| `rx7_95_134` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_134.jpg` | `JM1FD3331S0400173` | Montego Blue | 1782×1188 | `front` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c7387fa5557775cb743f87fc02d6cb831afb20b2/photos/application/s-bXUyw7H/edit/UiVrS.jpg?t=175038128020) |
| `rx7_95_135` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_135.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1387 | `side_L` | `golden_hour` | `wide` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c7387fa5557775cb743f87fc02d6cb831afb20b2/photos/application/s-wKme0Ou/edit/PfoSx.jpg?t=175038130049) |
| `rx7_95_136` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_136.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1386 | `rear_34_L` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c7387fa5557775cb743f87fc02d6cb831afb20b2/photos/application/s-IesKg9F/edit/p9704.jpg?t=175038133690) |
| `rx7_95_137` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_137.jpg` | `JM1FD3336S0400203` | Montego Blue Metallic | 1729×972 | `side_L` | `overcast` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2019/01/1995_mazda_rx-7_1549586385c1c474674751f9410820190205_110727_driverside_cropped.jpg) |
| `rx7_95_138` | `.afk/refs/1995-rx7/03_angles_full/rx7_95_138.jpg` | `JM1FD3336S0400203` | Montego Blue Metallic | 2048×1072 | `side_R` | `overcast` | `mid` | `side_profile` | [image](https://bringatrailer.com/wp-content/uploads/2019/01/1995_mazda_rx-7_15494027416a67de927e77920190205_110801_passenside_cropped.jpg) |
| `rx7_95_139` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_139.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `front_34_L` | `studio` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/59339d5e07287c702e69307de910cceaa69c1d04/photos/30DWnZxR-PLQ-ujJ6dV-(edit).jpg?t=168212503130) |
| `rx7_95_140` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_140.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `front` | `studio` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/59339d5e07287c702e69307de910cceaa69c1d04/photos/30DWnZxR-lwM5GXRimg-(edit).jpg?t=168212507393) |
| `rx7_95_141` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_141.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `side_R` | `studio` | `mid` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/59339d5e07287c702e69307de910cceaa69c1d04/photos/30DWnZxR-L8JohPn3X5-(edit).jpg?t=168212478122) |
| `rx7_95_142` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_142.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `rear_34_R` | `studio` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/59339d5e07287c702e69307de910cceaa69c1d04/photos/30DWnZxR-UTVMYezB7h-(edit).jpg?t=168212487900) |
| `rx7_95_143` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_143.jpg` | `FD3S304530` | Brilliant Black | 2080×1386 | `rear` | `studio` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/59339d5e07287c702e69307de910cceaa69c1d04/photos/30DWnZxR-FaoXHCWPNq-(edit).jpg?t=168212516531) |
| `rx7_95_144` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_144.jpg` | `FD3S304530` | Brilliant Black | 2080×1307 | `side_L` | `studio` | `mid` | `side_profile` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-0_ZscdLdMBD.jpg?t=168201046406) |
| `rx7_95_145` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_145.jpg` | `FD3S304530` | Brilliant Black | 2080×1146 | `front_34_R` | `studio` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-oVTxB4DO1sU.jpg?t=168201047090) |
| `rx7_95_146` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_146.jpg` | `FD3S304530` | Brilliant Black | 2080×1387 | `front_34_L_low` | `studio` | `tight` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s--o3wZ83TtaP.jpg?t=168201047246) |
| `rx7_95_147` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_147.jpg` | `FD3S304530` | Brilliant Black | 2080×1224 | `rear_high_34_L` | `studio` | `tight` | `rear_deck_wing` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-YOAB1Bc2qV.jpg?t=168201054401) |
| `rx7_95_148` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_148.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1536 | `rear` | `indoor_garage` | `mid` | `taillights_lit` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_16193028053ccc41357dIMG_3117-scaled.jpg) |
| `rx7_95_149` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_149.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `rear_low` | `indoor_garage` | `tight` | `rear_bumper_exhaust` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/161896506645d98c3ccc41357dP1070593-scaled.jpg) |
| `rx7_95_150` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_150.jpg` | `FD3S305592` | Gray | 2080×1386 | `front_34_L` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c51905b0000b639a185eeb080dd879bf007f5604/photos/application/s-WCNOscDijlQ/edit/bG2l7.jpg?t=173255322531) |
| `rx7_95_151` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_151.jpg` | `FD3S305592` | Gray | 2080×1386 | `front` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c51905b0000b639a185eeb080dd879bf007f5604/photos/application/s-8CZKx4DcnKk/edit/8BKPN.jpg?t=173255396381) |
| `rx7_95_152` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_152.jpg` | `FD3S305592` | Gray | 2080×1387 | `rear_34_L` | `golden_hour` | `wide` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c51905b0000b639a185eeb080dd879bf007f5604/photos/application/s-jf8cnkPjQk/edit/EiBya.jpg?t=173255377321) |
| `rx7_95_153` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_153.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_34_L_low` | `golden_hour` | `wide` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-zV6ohhEJYo.jpg?t=173211379965) |
| `rx7_95_154` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_154.jpg` | `FD3S305592` | Gray | 2080×1390 | `rear_34_L_low` | `golden_hour` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-Z5jbTAZ9m4.jpg?t=173211378987) |
| `rx7_95_155` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_155.jpg` | `FD3S305592` | Gray | 2080×1389 | `rear` | `golden_hour` | `wide` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-FEKU5Bb7s6.jpg?t=173211378409) |
| `rx7_95_156` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_156.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_high_34_R` | `golden_hour` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/application/s-WSYf6-BxTkB.jpg?t=173211380966) |
| `rx7_95_157` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_157.jpg` | `JM1FD3333S0400529` | Silver | 2080×1386 | `front_34_L` | `golden_hour` | `wide` | `popups_raised_lit` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/1477bbe21e8d6b5e719c7c3ccab577fd47dd8cc3/photos/exterior/9nmGmyRJ-J__yPGE/edit/u_thF.jpg?t=176489779237) |
| `rx7_95_158` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_158.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_34_R` | `golden_hour` | `wide` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-fggA0hk.jpg?t=176400907412) |
| `rx7_95_159` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_159.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_34_R` | `shade` | `mid` | `popups_raised` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-MbaNULAauC.jpg?t=172257991248) |
| `rx7_95_160` | `.afk/refs/1995-rx7/04_indoor_studio_dusk/rx7_95_160.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_34_R` | `shade` | `mid` | `full_exterior` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-JKbe9wd5cd.jpg?t=172257986486) |
| `rx7_95_161` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_161.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front` | `direct_sun` | `macro` | `front_bumper_lamp` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-6Rk0F8vsgg.jpg?t=172257976031) |
| `rx7_95_162` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_162.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_low` | `direct_sun` | `macro` | `front_bumper_mouth` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-KhTF80Aim4.jpg?t=172257996772) |
| `rx7_95_163` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_163.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `front_high` | `direct_sun` | `macro` | `nose_emblem` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-sJI634vPO.jpg?t=172257973761) |
| `rx7_95_164` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_164.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `front_low` | `golden_hour` | `macro` | `front_bumper_mouth` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-CJMHcgY.jpg?t=176400907412) |
| `rx7_95_165` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_165.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_low` | `indoor_garage` | `macro` | `front_bumper_lip` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_16018691493b2b35ext-front-left-corner-1-scaled.jpg) |
| `rx7_95_166` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_166.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_low` | `indoor_garage` | `macro` | `front_bumper_mouth` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_1601869181854b9545b9d9d63b2ext-front-bumper-scaled.jpg) |
| `rx7_95_167` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_167.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `front_high` | `indoor_garage` | `macro` | `nose_emblem` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1618964908c45d98c3ccc41357dP1070694-scaled.jpg) |
| `rx7_95_168` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_168.jpg` | `JM1FD3338S0400333` | Vintage Red | 2048×1536 | `front_high` | `overcast` | `macro` | `nose_emblem` | [image](https://bringatrailer.com/wp-content/uploads/2020/09/1995_mazda_rx-7_1600731535887f2f2IMG_20200921_155726-scaled.jpg) |
| `rx7_95_169` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_169.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_L` | `indoor_garage` | `tight` | `fender_scoop_shutline` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_161990147774a67673P1070722-scaled.jpg) |
| `rx7_95_170` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_170.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_L` | `indoor_garage` | `macro` | `fender_scoop` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1618964920806c45d98c3ccc413P1070692-scaled.jpg) |
| `rx7_95_171` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_171.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_R` | `indoor_garage` | `macro` | `fender_scoop` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/161896488398c3ccc41357dP1070698-scaled.jpg) |
| `rx7_95_172` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_172.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_R` | `direct_sun` | `macro` | `fender_scoop_shutline` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw--Wz5kcVYZ.jpg?t=172257991570) |
| `rx7_95_173` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_173.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `side_high` | `direct_sun` | `macro` | `door_shutline` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_1601868842ac20f6a854ext-ding-left-2-scaled.jpg) |
| `rx7_95_174` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_174.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_high` | `indoor_garage` | `macro` | `cowl_wipers` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_16018688293b2b35ext-ding-front-wiper-1-scaled.jpg) |
| `rx7_95_175` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_175.jpg` | `JM1FD3337S0400310` | Vintage Red | 2048×1536 | `front_34_L` | `indoor_garage` | `macro` | `cowl_grille` | [image](https://bringatrailer.com/wp-content/uploads/2020/10/1995_mazda_rx-7_1614642965545b9d9d63b2b35ext-ding-windshield-wiper-1-scaled.jpg) |
| `rx7_95_176` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_176.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `front_34_R` | `direct_sun` | `macro` | `apillar_hood_seam` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_369d3844-b923-4393-871a-fdead3e1b770-bauudf-39478-39478-scaled.jpg) |
| `rx7_95_177` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_177.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `front_34_R` | `direct_sun` | `macro` | `side_mirror` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_15690995255ef66e7dff9f98764d1995_mazda_rx-7_1569099524208495d56fbf40f80-4143-4f40-b775-ba80942312db-UmFZws.jpg) |
| `rx7_95_178` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_178.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `rear_34_L` | `direct_sun` | `macro` | `side_mirror` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-rvI-wFPfRs.jpg?t=172257989727) |
| `rx7_95_179` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_179.jpg` | `FD3S305592` | Gray | 2080×1390 | `front_34_R` | `golden_hour` | `macro` | `side_mirror` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/c3c04a503c3298359c62c66910a0ec15d0740998/photos/9QYeeBdY-nfSDd0v5gv.jpg?t=173274415806) |
| `rx7_95_180` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_180.jpg` | `FD3S05227` | Silver | 2080×2773 | `top_down` | `overcast_snow` | `macro` | `side_mirror` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-haVZbpa.jpeg?t=176495259773) |
| `rx7_95_181` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_181.jpg` | `JM1FD3330S0400052` | Silver Stone Metallic | 2048×1365 | `side_L` | `indoor_garage` | `macro` | `door_handle` | [image](https://bringatrailer.com/wp-content/uploads/2021/04/1995_mazda_rx-7_16199014326874a6P1070735-scaled.jpg) |
| `rx7_95_182` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_182.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_L` | `golden_hour` | `macro` | `door_handle` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-uFkjz0W.jpg?t=176400907412) |
| `rx7_95_183` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_183.jpg` | `FD3S05227` | Silver | 2080×2773 | `side_R` | `overcast_snow` | `macro` | `door_handle` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/9278fe8e89b33e8ae23b7b17893cea292c26467c/photos/exterior/rGqnzpZj-0u3HRny.jpeg?t=176495099852) |
| `rx7_95_184` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_184.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `side_L` | `golden_hour` | `tight` | `side_glass` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-VdAsXxu.jpg?t=176400907412) |
| `rx7_95_185` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_185.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `top_34_L` | `golden_hour` | `tight` | `double_bubble_roof` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-o0f_Urz.jpg?t=176400907412) |
| `rx7_95_186` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_186.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `top_down` | `direct_sun` | `tight` | `roof_top` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_460051df-dbec-434f-8a72-014feac17347-ozlouG-39491-39492-scaled.jpg) |
| `rx7_95_187` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_187.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `rear_top` | `golden_hour` | `tight` | `rear_hatch_glass` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-2u0hfdc.jpg?t=176400907412) |
| `rx7_95_188` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_188.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `rear_34_L` | `direct_sun` | `tight` | `rear_hatch_glass` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099754dff9f98764da1995_mazda_rx-7_156909975308495d565eb4d637c9-6777-4f9f-be4f-581527826db4-8uCjJW.jpg) |
| `rx7_95_189` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_189.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `side_L` | `direct_sun` | `macro` | `fuel_door` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-ouGfIHoZxp.jpg?t=172257991432) |
| `rx7_95_190` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_190.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1300 | `side_L` | `golden_hour` | `macro` | `fuel_door` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/f19975f427316ab25c9ca0819101590898f929b3/photos/application/s-giCVjM4.jpg?t=174890462054) |
| `rx7_95_191` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_191.jpg` | `JM1FD3331S0400173` | Montego Blue | 2080×1300 | `rear_high_34_R` | `golden_hour` | `tight` | `rear_spoiler` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/f19975f427316ab25c9ca0819101590898f929b3/photos/application/s-BeErsvs.jpg?t=174890462633) |
| `rx7_95_192` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_192.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `side_L` | `studio` | `macro` | `rear_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-XzRGVUL4Wm.jpg?t=168201055965) |
| `rx7_95_193` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_193.jpg` | `FD3S304530` | Brilliant Black | 2080×1389 | `side_R` | `studio` | `macro` | `rear_wheel_arch` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/13a8c2da829fb2776b2f2aa8e5b58e2197727fac/photos/s-N7vdkkTr7c.jpg?t=168201055981) |
| `rx7_95_194` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_194.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `rear_34_L` | `direct_sun` | `macro` | `taillights` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_1569099801495d565ef66e1995_mazda_rx-7_1569099800f9f98764da9713707b-7a76-49b9-9372-602bbacd60b9-uJgqSx.jpg) |
| `rx7_95_195` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_195.jpg` | `JM1FD3339S0400454` | Vintage Red | 2048×1365 | `rear` | `direct_sun` | `macro` | `reverse_lamp` | [image](https://bringatrailer.com/wp-content/uploads/2019/07/1995_mazda_rx-7_15690998159f98764da1995_mazda_rx-7_15690998145ef66e7dff9f98764d22fb4690-f039-4dda-91bd-c27286cd0cde-ftMuit.jpg) |
| `rx7_95_196` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_196.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `rear_34_L` | `golden_hour` | `macro` | `taillights_kouki` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-TWDApnw.jpg?t=176400907412) |
| `rx7_95_197` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_197.jpg` | `JM1FD3333S0400529` | Silver | 2080×1387 | `rear_34_R` | `golden_hour` | `macro` | `taillights_kouki` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/956e91dbaa99e44e880db6b925535ed653cb2eee/photos/exterior/9nmGmyRJ-yY-9S00.jpg?t=176400907412) |
| `rx7_95_198` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_198.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `rear_34_L` | `direct_sun` | `macro` | `taillights` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_fab5d5a6-157f-4c8c-af03-c826caf458d5-cUst4j-39454-39455-scaled.jpg) |
| `rx7_95_199` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_199.jpg` | `JM1FD3334S0400300` | Chaste White | 2048×1365 | `rear_low` | `direct_sun` | `macro` | `exhaust` | [image](https://bringatrailer.com/wp-content/uploads/2026/08/1995_mazda_rx-7-uscan_1995_mazda_rx-7-uscan_245ce57a-dc34-487d-ad41-588dc84a8c73-GQuDmF-39483-39484-scaled.jpg) |
| `rx7_95_200` | `.afk/refs/1995-rx7/05_exterior_details/rx7_95_200.jpg` | `JM1FD3335S0400399` | Brilliant Black | 2080×1384 | `rear` | `direct_sun` | `macro` | `rear_badges` | [image](https://media.carsandbids.com/cdn-cgi/image/width=1600,quality=82/342434b298d7ee6d7f7116fa89d4fa1301215358/photos/rj4gdDEw-EjNmjQ3hV.jpg?t=172257993876) |
