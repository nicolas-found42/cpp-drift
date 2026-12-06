# Mazda RX-7 FD3S Series 8 / Spirit R: reference image catalog

This catalog lists the photos and drawings used to calibrate the procedural model. It sits beside
`rx7-fd3s-model-research.md`. The files are stored locally under `.afk/refs/`, which git excludes
through `.git/info/exclude`. This repository holds only the URLs, the rights and the findings, never
the image bytes. Many of the photos are third-party copyright (for example the Bring a Trailer
photos) and are kept as local reference only.

Compiled 2026-12-05. Every kept image was opened and inspected. Each file was checked with `file`,
and its resolution comes from the file itself.

## How this set was gathered

- **Wikimedia Commons**: the API crawled the FD3S, FD 1999/2000 and Spirit R categories one level
  deep (339 files). 134 plausible files were triaged on contact sheets and 48 were downloaded. 38
  were kept. Licences come from the Commons `extmetadata`. Files larger than 2560 px were taken from
  the 1920 px or 3840 px thumbnail bucket.
- **Bring a Trailer**: listing <https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/>, a 1999
  GF-FD3S Type RS in Innocent Blue Mica, RHD JDM import, sold February 2025. Its page embeds 24
  full-size gallery images. All 24 were downloaded at 1.2 s spacing (robots.txt sets
  `Crawl-delay: 1`) and 5 were kept. The other 19 show the underbody, the engine bay, paint
  close-ups and the auction sheet. The auction sheet confirms GF-FD3S, Type RS.
- **FD bodyshop manual** (Mazda 3256-10-92A, from <http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf>,
  80 pp.): the PDF and PNG renders of PDF pages 18–25 (manual pp. 15–22, "Body dimensions") are in
  `drawings/`.
- **Mazda newsroom**: the only FD press photo found (`0325.jpg`) is 400×230 px and was not kept.
  The newsroom HTML pages for the Series 8 / Spirit R give no exterior dimensions.
- **Cars & Bids**: one listing was found, <https://carsandbids.com/auctions/9QogjOMd/1999-mazda-rx-7-type-r>.
  It was not downloaded.

**Totals:** 43 photos kept, plus the manual PDF and 8 page renders. 10 downloaded Commons files
were discarded (c027/c028 modified Type R, c045 and c052 duplicates, c116 hood open, c120–c122
aftermarket exhaust and markers, c125/c127 duplicates of c126). 19 BaT files were discarded. About
85 further Commons files were rejected at the contact-sheet stage: modified cars, Series 6/7 cars,
fixed-headlamp conversions, US-market cars and photos too small to use.

**Refusals:** `upload.wikimedia.org` answered HTTP 429 ("Too many requests") several times to the
generic User-Agent `rx7-reference-research/1.0`. The requests were slowed to one every 10–15 s and
sent to the thumbnail buckets, after which they succeeded. No other site refused a request. The
2560 px thumbnail bucket returns HTTP 400 (it is not a standard bucket).

**Conventions used below:** "aft of the front axle" means measured rearward from the front wheel
centre. Heights are measured above the ground. Left and right are the car's own, so the left side
carries the fuel door. Measurements marked *photogrammetry* come from a 2048 px near-orthographic
side photo (b1_06), scaled by the 2425 mm wheelbase. That gives 2.03 mm/px in the plane of the
wheels. Treat them as ±5–8 %. Measurements from oblique close-ups are ±10–15 %.

## Coverage summary

| Topic | Images (IDs) | Count | Gaps |
|---|---|---|---|
| Front | c056, c046 (+c053) | 3 | none |
| Front 3/4 L | c059, c068, c023, c024, c117, c132, b1_04, c057 | 8 | none |
| Front 3/4 R | c004, c037, c009, c126, c053 | 5 | none |
| Side L | c060, b1_06 | 2 | only 2, but b1_06 is near-orthographic |
| Side R | c008 (c009 is partly side-on) | 1–2 | no clean right profile |
| Rear 3/4 L | c061, c003, c038, c051, c133, c119, c077 | 7 | none |
| Rear 3/4 R | b1_07, c017 | 2 | c017 is modified |
| Rear | c062 (+c071 low) | 2 | only one clean straight-on rear |
| Top / high | c046 (slightly high) | 0–1 | **no true top or high view found** |
| Low | c024, c071, c077 | 3 | none |
| Spirit R badge + amber repeater | c067, c066, c118, c123, c050, c060 | 6 | none |
| Scoop | c118, c123, c066, b1_06 | 4 | none |
| Pop-ups closed / raised | closed: c056, c059, c060, b1_04; raised: c057, c058 | 4 / 2 | **no side view with lamps raised** |
| Cowl, wipers, A-pillar, mirror | c063, b1_06, b1_04, c132, c057, c009 | 6 | cowl grille itself not seen close up |
| Side glass, door shut lines | b1_06, c060, c063, c118 | 4 | none |
| Left fuel door | b1_06, b1_04, c061, c003, c133 | 5 | none |
| Kouki taillight bar | c065, c062, c076, c133, b1_07, c061 | 6 | **no lit or night photo** |
| Series 8 wing | c062, c061, c076, c003, b1_07 | 5 | none |
| Front fascia, mouth, ducts | c056, c046, c064, c132, b1_04 | 5 | none |
| JDM front plate (330×165) | c046 (real JDM plate), c056/c057/c059 (Mazda "RX-7" display plate) | 4 | c132's plate is blurred; BaT plate is a US dealer plate |
| Rear plate pocket | c062, c061, c051, c133, b1_07 | 5 | none |
| BBS wheels and brakes | c066, c118, c123, c008, c060 | 5 | none |
| Interior / dash | c946, c947, b1_01, b1_02, c063 (through glass) | 5 | none |
| Orthographic drawings | bodyshop manual pp. 15–22 (body-in-white datums only) | 1 | **no exterior orthographic views found** |

Several images cover more than one topic, so each file is stored once, in its primary folder.
Nothing was found to put in `scoop/`, `glass_shutlines/`, `fuel_door/`, `plates/` or
`wheels_brakes/` beyond the files listed above under other folders. Those folders were therefore not
created.

## Images

### Angles

**[c056] `angles/front_spiritR-typeA_titaniumgrey_brandspace.jpg`**  
- Angle/subject: Front, straight on, lids closed  
- Car: 2002 Spirit R Type A, Titanium Grey (Mazda Brand Space Osaka car)  
- Calibrates: Front fascia proportions, plate plinth, mouth, side ducts, pop-up lids closed  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/d/dc/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%281%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(1).jpg

**[c046] `angles/front_high_typeRS_silver.jpg`**  
- Angle/subject: Front, slightly high, near straight  
- Car: GF-FD3S Type RS, silver, JDM plate fitted  
- Calibrates: JDM front plate position and size vs mouth; fog lamps in side ducts (RS)  
- Resolution: 1920x1280  
- Rights: CC0 (先従隗始), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Mazda_GF-FD3S_RX-7_Type_RS_%2823021116283%29.jpg/1920px-Mazda_GF-FD3S_RX-7_Type_RS_%2823021116283%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_GF-FD3S_RX-7_Type_RS_(23021116283).jpg

**[c059] `angles/front34L_spiritR-typeA_titaniumgrey_brandspace.jpg`**  
- Angle/subject: Front 3/4 left, lids closed  
- Car: 2002 Spirit R Type A, Titanium Grey (Brand Space)  
- Calibrates: Front 3/4 shape, hood/fender lines, pop-up lids flush  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/c/ce/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%282%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(2).jpg

**[c068] `angles/front34L_spiritR-typeA_titaniumgrey_museum.jpg`**  
- Angle/subject: Front 3/4 left  
- Car: Spirit R Type A, Titanium Grey (Mazda Museum)  
- Calibrates: Front 3/4 shape, amber repeater + badge, BBS wheels  
- Resolution: 1920x1080  
- Rights: CC BY 4.0 (Aos.1905), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/2/2a/Mazda_RX-7_Spirit_R_%28FD3S%29_%28front_three-quarter_view%29_at_Mazda_Museum.jpg/1920px-Mazda_RX-7_Spirit_R_%28FD3S%29_%28front_three-quarter_view%29_at_Mazda_Museum.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_Spirit_R_(FD3S)_(front_three-quarter_view)_at_Mazda_Museum.jpg

**[c023] `angles/front34L_spiritR-typeA_titaniumgrey_c023.jpg`**  
- Angle/subject: Front 3/4 left  
- Car: GF-FD3S Spirit R Type A, Titanium Grey (chrome mirrors = non-stock)  
- Calibrates: Front 3/4 shape (ignore mirrors)  
- Resolution: 1920x1440  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/b/b9/Mazda_GF-FD3S_RX-7_Spirit_R_Type_A_%2819092910110%29.jpg/1920px-Mazda_GF-FD3S_RX-7_Spirit_R_Type_A_%2819092910110%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_GF-FD3S_RX-7_Spirit_R_Type_A_(19092910110).jpg

**[c024] `angles/front34L_spiritR-typeB_titaniumgrey_c024.jpg`**  
- Angle/subject: Front 3/4 left, low  
- Car: GF-FD3S Spirit R Type B, Titanium Grey; gold wheels look non-stock  
- Calibrates: Front 3/4 shape, low eye height  
- Resolution: 1920x1440  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Mazda_GF-FD3S_RX-7_Spirit_R_Type_B_%2819033100170%29.jpg/1920px-Mazda_GF-FD3S_RX-7_Spirit_R_Type_B_%2819033100170%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_GF-FD3S_RX-7_Spirit_R_Type_B_(19033100170).jpg

**[c117] `angles/front34L_spiritR_titaniumgrey_FD775.jpg`**  
- Angle/subject: Front 3/4 left  
- Car: Spirit R, Titanium Grey (Australian plate FD-775); clear side repeaters, non-stock-looking wheels  
- Calibrates: Front 3/4 shape (ignore repeater colour/wheels)  
- Resolution: 1920x1440  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/1/16/Mazda_RX7_Spirit_R_%2826593591848%29.jpg/1920px-Mazda_RX7_Spirit_R_%2826593591848%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX7_Spirit_R_(26593591848).jpg

**[c132] `angles/front34L_series8_blue_parking.jpg`**  
- Angle/subject: Front 3/4 left  
- Car: Series 8 (fog lamps = Type RS/RB class), Innocent Blue Mica; aftermarket multi-spoke wheels  
- Calibrates: Front 3/4, fascia with fog lamps, wipers parked  
- Resolution: 1920x1440  
- Rights: CC0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/The_frontview_of_Mazda_RX-7_%28FD3S%29.JPG/1920px-The_frontview_of_Mazda_RX-7_%28FD3S%29.JPG  
- Page: https://commons.wikimedia.org/wiki/File:The_frontview_of_Mazda_RX-7_(FD3S).JPG

**[b1_04] `angles/front34L_1999typeRS_innocentblue_bat.jpg`**  
- Angle/subject: Front 3/4 left, studio  
- Car: 1999 GF-FD3S Type RS, Innocent Blue Mica; aftermarket front lip, US dealer plate  
- Calibrates: Front 3/4 proportions, fog lamps, wipers, mirror, fuel door  
- Resolution: 2048x1365  
- Rights: Copyright (BaT listing photo); local reference only  
- Source: https://bringatrailer.com/wp-content/uploads/2025/01/1999_mazda_rx-7-jdm_o5a5651-75295.jpg  
- Page: https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/

**[c004] `angles/front34R_1999typeRB-S_silver.jpg`**  
- Angle/subject: Front 3/4 right  
- Car: 1999 Type RB S Package, silver  
- Calibrates: Front 3/4 right shape, fog lamps, lip  
- Resolution: 1920x1100  
- Rights: CC0 (TTTNIS), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/7/7f/1999_Mazda_RX-7_Type_RB_S_Package.jpg/1920px-1999_Mazda_RX-7_Type_RB_S_Package.jpg  
- Page: https://commons.wikimedia.org/wiki/File:1999_Mazda_RX-7_Type_RB_S_Package.jpg

**[c037] `angles/front34R_typeRB_silver.jpg`**  
- Angle/subject: Front 3/4 right  
- Car: GF-FD3S Type RB, silver; aftermarket wheels  
- Calibrates: Front 3/4 right shape  
- Resolution: 1920x1280  
- Rights: CC0 (先従隗始), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/c/c6/Mazda_GF-FD3S_RX-7_Type_RB_%2823101512582%29.jpg/1920px-Mazda_GF-FD3S_RX-7_Type_RB_%2823101512582%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_GF-FD3S_RX-7_Type_RB_(23101512582).jpg

**[c009] `angles/front34R_spiritR_white.jpg`**  
- Angle/subject: Front 3/4 right / right side  
- Car: 2002 Spirit R, Pure White  
- Calibrates: Right side, mirror/A-pillar junction, repeater+badge  
- Resolution: 1920x1080  
- Rights: CC BY-SA 4.0 (名古屋太郎), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/3/38/200209_FD3S_spirit_R.jpg/1920px-200209_FD3S_spirit_R.jpg  
- Page: https://commons.wikimedia.org/wiki/File:200209_FD3S_spirit_R.jpg

**[c008] `angles/side_right_spiritR_white_centrair.jpg`**  
- Angle/subject: Right side, slight front 3/4  
- Car: 2002 Spirit R, Pure White (Chubu Centrair)  
- Calibrates: Right side profile, BBS + red calipers, badge  
- Resolution: 1920x1920  
- Rights: CC0 (名古屋太郎), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/9/9c/200209_FD3S_Chubu_Centrair_International_Airport.jpg/1920px-200209_FD3S_Chubu_Centrair_International_Airport.jpg  
- Page: https://commons.wikimedia.org/wiki/File:200209_FD3S_Chubu_Centrair_International_Airport.jpg

**[c126] `angles/front34R_spiritR_white_uk-show.jpg`**  
- Angle/subject: Front 3/4 right  
- Car: Spirit R, Pure White (British Motor Show 2006, Mazda UK car); clear repeaters  
- Calibrates: Front 3/4 right shape  
- Resolution: 1920x1186  
- Rights: CC BY-SA 2.0 (Mike Roberts from London, United Kingdom), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/5/52/Mazda_RX7_at_British_International_Motor_Show_2006_%28cropped-2%29.jpg/1920px-Mazda_RX7_at_British_International_Motor_Show_2006_%28cropped-2%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX7_at_British_International_Motor_Show_2006_(cropped-2).jpg

**[c053] `angles/front34R_spiritR_white_alanD.jpg`**  
- Angle/subject: Front 3/4 right  
- Car: Spirit R, Pure White (same UK heritage car as c126); clear repeaters  
- Calibrates: Front fascia and plate plinth  
- Resolution: 1920x1440  
- Rights: CC BY 2.0 (Alan_D from Crawley, United Kingdom), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/f/f3/Mazda_RX-7_-_Flickr_-_Alan_D.jpg/1920px-Mazda_RX-7_-_Flickr_-_Alan_D.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_-_Flickr_-_Alan_D.jpg

**[c060] `angles/side_left_spiritR-typeA_titaniumgrey_brandspace.jpg`**  
- Angle/subject: Left side, near profile  
- Car: 2002 Spirit R Type A, Titanium Grey (Brand Space)  
- Calibrates: Side profile, repeater/badge/scoop/door shut line, fuel door  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(3).jpg

**[b1_06] `angles/side_left_1999typeRS_innocentblue_bat.jpg`**  
- Angle/subject: Left side, near-orthographic studio profile  
- Car: 1999 GF-FD3S Type RS, Innocent Blue Mica; aftermarket front lip  
- Calibrates: Side profile photogrammetry: wheelbase scale, repeater, scoop, fuel door, belt line, mirror, wipers  
- Resolution: 2048x1365  
- Rights: Copyright (BaT listing photo); local reference only  
- Source: https://bringatrailer.com/wp-content/uploads/2025/01/1999_mazda_rx-7-jdm_o5a5678-75343.jpg  
- Page: https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/

**[b1_07] `angles/rear34R_1999typeRS_innocentblue_bat.jpg`**  
- Angle/subject: Rear 3/4 right, studio  
- Car: 1999 GF-FD3S Type RS, Innocent Blue Mica; rear wiper; US dealer plate  
- Calibrates: Rear 3/4 right, smoked Kouki taillights, lower pods, wing  
- Resolution: 2025x1350  
- Rights: Copyright (BaT listing photo); local reference only  
- Source: https://bringatrailer.com/wp-content/uploads/2025/01/1999_mazda_rx-7-jdm_o5a5690-75324.jpg  
- Page: https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/

**[c017] `angles/rear34R_jdm_white_modified.jpg`**  
- Angle/subject: Rear 3/4 right  
- Car: JDM FD, white; aftermarket wheels and exhaust  
- Calibrates: Rear 3/4 right surfaces, CHMSL, lower pods (ignore exhaust/wheels)  
- Resolution: 2357x1413  
- Rights: Public domain (Bull-Doser at English Wikipedia), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/c/cb/JDM-Spec_Mazda_RX-7_FD_--_Rear.JPG  
- Page: https://commons.wikimedia.org/wiki/File:JDM-Spec_Mazda_RX-7_FD_--_Rear.JPG

**[c061] `angles/rear34L_spiritR-typeA_titaniumgrey_brandspace.jpg`**  
- Angle/subject: Rear 3/4 left  
- Car: 2002 Spirit R Type A, Titanium Grey (Brand Space)  
- Calibrates: Rear 3/4 left, Spirit R wing, taillights, fuel door  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%284%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%284%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(4).jpg

**[c003] `angles/rear34L_1999typeRB-S_silver.jpg`**  
- Angle/subject: Rear 3/4 left  
- Car: 1999 Type RB S Package, silver  
- Calibrates: Rear 3/4 left, fuel door, wing  
- Resolution: 1920x1074  
- Rights: CC0 (TTTNIS), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/5/5c/1999_Mazda_RX-7_Type_RB_S_Package_rear.jpg/1920px-1999_Mazda_RX-7_Type_RB_S_Package_rear.jpg  
- Page: https://commons.wikimedia.org/wiki/File:1999_Mazda_RX-7_Type_RB_S_Package_rear.jpg

**[c038] `angles/rear34L_typeRB_silver.jpg`**  
- Angle/subject: Rear 3/4 left  
- Car: GF-FD3S Type RB, silver; aftermarket wheels/exhaust  
- Calibrates: Rear 3/4 left (ignore wheels/exhaust)  
- Resolution: 1920x1280  
- Rights: CC0 (先従隗始), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/4/42/Mazda_GF-FD3S_RX-7_Type_RB_%2823101512592%29.jpg/1920px-Mazda_GF-FD3S_RX-7_Type_RB_%2823101512592%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_GF-FD3S_RX-7_Type_RB_(23101512592).jpg

**[c051] `angles/rear34L_series8_red.jpg`**  
- Angle/subject: Rear 3/4 left  
- Car: FD3S rear, Vintage Red, S8 wing  
- Calibrates: Rear 3/4 left, plate pocket, lower pods  
- Resolution: 2141x1460  
- Rights: CC0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/f/fe/Mazda_RX-7_%28FD3S%29_rear_%28cropped%29.JPG  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_(FD3S)_rear_(cropped).JPG

**[c133] `angles/rear34L_series8_blue_parking.jpg`**  
- Angle/subject: Rear 3/4 left  
- Car: Same blue Series 8 as c132; aftermarket wheels, rear wiper  
- Calibrates: Rear 3/4 left, smoked taillights (amber outer), lower pod, fuel door  
- Resolution: 1920x1397  
- Rights: CC0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/The_rearview_of_Mazda_RX-7_%28FD3S%29.JPG/1920px-The_rearview_of_Mazda_RX-7_%28FD3S%29.JPG  
- Page: https://commons.wikimedia.org/wiki/File:The_rearview_of_Mazda_RX-7_(FD3S).JPG

**[c119] `angles/rear34L_spiritR_titaniumgrey_c119.jpg`**  
- Angle/subject: Rear 3/4 left (hood open)  
- Car: Spirit R, Titanium Grey; aftermarket exhaust, chrome mirrors  
- Calibrates: Rear 3/4 left (ignore exhaust)  
- Resolution: 1920x1440  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/Mazda_RX7_Spirit_R_%2838130752464%29.jpg/1920px-Mazda_RX7_Spirit_R_%2838130752464%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX7_Spirit_R_(38130752464).jpg

**[c062] `angles/rear_spiritR-typeA_titaniumgrey_brandspace.jpg`**  
- Angle/subject: Rear, straight on  
- Car: 2002 Spirit R Type A, Titanium Grey (Brand Space)  
- Calibrates: Rear elevation: taillight bar, CHMSL, lower pods, plate pocket, wing, twin tips  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(5).jpg

**[c071] `angles/rear_low_spiritR_white.jpg`**  
- Angle/subject: Rear, low  
- Car: Spirit R, white; aftermarket exhaust  
- Calibrates: Low rear view, wing underside  
- Resolution: 1920x1191  
- Rights: CC BY-SA 2.0 (Shadman Samee from Dhaka, Bangladesh), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/Mazda_RX-7_Spirit_R%2C_Bangladesh._%2839899728104%29.jpg/1920px-Mazda_RX-7_Spirit_R%2C_Bangladesh._%2839899728104%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_Spirit_R,_Bangladesh._(39899728104).jpg

**[c077] `angles/rear34L_low_silver.jpg`**  
- Angle/subject: Rear 3/4 left, low  
- Car: FD3S, light silver/blue, S8 wing  
- Calibrates: Low rear view, taillights, lower pod  
- Resolution: 1920x1275  
- Rights: CC BY 2.0 (Aaron Lai), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/Mazda_RX-7_rear.jpg/1920px-Mazda_RX-7_rear.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_rear.jpg


### Spirit R badge, repeater, scoop

**[c118] `badge_repeater/fender_right_spiritR_badge_repeater_scoop.jpg`**  
- Angle/subject: Right front fender close-up  
- Car: Spirit R, Titanium Grey (Australian DNR car); black mesh in scoop  
- Calibrates: Badge vs repeater vs scoop vs door shut line  
- Resolution: 3840x2880  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Mazda_RX7_Spirit_R_%2827070061199%29.jpg/3840px-Mazda_RX7_Spirit_R_%2827070061199%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX7_Spirit_R_(27070061199).jpg

**[c123] `badge_repeater/fender_left_spiritR_badge_scoop.jpg`**  
- Angle/subject: Left front fender close-up  
- Car: Spirit R, Titanium Grey; clear repeater (non-JDM)  
- Calibrates: Badge vs scoop vs door shut line  
- Resolution: 3840x2880  
- Rights: CC BY 2.0 (FotoSleuth), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Mazda_RX7_Spirit_R_%2843716739550%29.jpg/3840px-Mazda_RX7_Spirit_R_%2843716739550%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX7_Spirit_R_(43716739550).jpg

**[c066] `badge_repeater/fender_left_spiritR-typeA_wheel_repeater_badge.jpg`**  
- Angle/subject: Left front wheel + fender  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Badge/repeater size ratio, BBS wheel, red caliper, scoop  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/1/10/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(9).jpg

**[c050] `badge_repeater/fender_left_spiritR_black.jpg`**  
- Angle/subject: Left front fender / side  
- Car: Spirit R, Brilliant Black; aftermarket gold wheels  
- Calibrates: Amber repeater + badge on dark paint  
- Resolution: 1600x1200  
- Rights: CC0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/1/16/Mazda_RX-7_%28FD3S%29_SPIRIT_R.JPG  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_(FD3S)_SPIRIT_R.JPG

**[c067] `badge_repeater/badge_spiritR_closeup_brandspace.jpg`**  
- Angle/subject: Spirit R badge, square-on close-up  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Badge artwork and outline  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S).jpg


### Cowl, A-pillar, mirror

**[c063] `cowl_apillar_mirror/mirror_left_sail_spiritR-typeA_brandspace.jpg`**  
- Angle/subject: Left mirror, black sail, A-pillar foot  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Mirror stalk on door skin, black triangular sail, belt moulding, A-pillar  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/9/92/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%286%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(6).jpg


### Pop-up headlamps

**[c057] `popups/popups_raised_front34L_spiritR-typeA_brandspace.jpg`**  
- Angle/subject: Front 3/4 left, headlamps raised  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Raised pop-up height, lens position vs fender  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/b/b1/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%2810%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(10).jpg

**[c058] `popups/popup_raised_closeup_spiritR-typeA_brandspace.jpg`**  
- Angle/subject: Raised headlamp close-up  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Lid cap, black bucket, lens vs opening  
- Resolution: 2560x1920  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/4/48/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%2811%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(11).jpg


### Taillights

**[c065] `taillights/taillight_left_spiritR-typeA_brandspace.jpg`**  
- Angle/subject: Left taillight close-up  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: Kouki three round lamps: amber outer, red middle and inner; smoked housing  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/9/91/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%288%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%288%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(8).jpg


### Wing

**[c076] `wing/wing_taillight_silver.jpg`**  
- Angle/subject: Wing + left taillight close-up  
- Car: FD3S silver, S8 wing  
- Calibrates: Series 8 wing end plate and stand, taillight bar  
- Resolution: 1920x1275  
- Rights: CC BY 2.0 (Aaron Lai), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/6/68/Mazda_RX-7_rear_wing.jpg/1920px-Mazda_RX-7_rear_wing.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_rear_wing.jpg


### Front fascia

**[c064] `fascia/front_combo_lamp_spiritR-typeA_brandspace.jpg`**  
- Angle/subject: Front bumper combination lamp close-up  
- Car: 2002 Spirit R Type A (Brand Space)  
- Calibrates: S8 front combo lamp: clear inner + amber outer round elements  
- Resolution: 1920x1440  
- Rights: CC BY-SA 4.0 (Tokumeigakarinoaoshima), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%287%29.jpg/1920px-Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%287%29.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Mazda_RX-7_SPIRIT_R_Type_A_(GF-FD3S)_(7).jpg


### Interior

**[c946] `interior/instrument_panel_spiritR.jpg`**  
- Angle/subject: Instrument cluster through steering wheel  
- Car: Spirit R  
- Calibrates: Dash/cluster  
- Resolution: 1920x1285  
- Rights: CC0 (名古屋太郎), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/b/b6/Instrument_panel_of_RX-7_sprt_R.jpg/1920px-Instrument_panel_of_RX-7_sprt_R.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Instrument_panel_of_RX-7_sprt_R.jpg

**[c947] `interior/speedometer_spiritR.jpg`**  
- Angle/subject: Speedometer  
- Car: Spirit R  
- Calibrates: Gauge face  
- Resolution: 1920x1626  
- Rights: CC0 (名古屋太郎), Wikimedia Commons  
- Source: https://upload.wikimedia.org/wikipedia/commons/thumb/7/7f/Speedometer_of_FD3S_sprt_R.jpg/1920px-Speedometer_of_FD3S_sprt_R.jpg  
- Page: https://commons.wikimedia.org/wiki/File:Speedometer_of_FD3S_sprt_R.jpg

**[b1_01] `interior/dash_wheel_1999typeRS_bat.jpg`**  
- Angle/subject: Dash and steering wheel  
- Car: 1999 Type RS (BaT)  
- Calibrates: Dash shape, wheel, centre stack  
- Resolution: 2048x1365  
- Rights: Copyright (BaT listing photo); local reference only  
- Source: https://bringatrailer.com/wp-content/uploads/2025/01/1999_mazda_rx-7-jdm_4o5a5714-75385.jpg  
- Page: https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/

**[b1_02] `interior/cabin_seat_1999typeRS_bat.jpg`**  
- Angle/subject: Driver seat and dash from door  
- Car: 1999 Type RS (BaT)  
- Calibrates: Seat, door card, dash from side  
- Resolution: 2048x1365  
- Rights: Copyright (BaT listing photo); local reference only  
- Source: https://bringatrailer.com/wp-content/uploads/2025/01/1999_mazda_rx-7-jdm_4o5a5723-75361.jpg  
- Page: https://bringatrailer.com/listing/1999-mazda-rx-7-jdm-3/

## Findings

### Q1. Spirit R fender badge

**Artwork, from the square-on close-up [c067] and confirmed in [c066], [c118], [c123]:**

- **Outline.** A rounded triangle with its point down, shaped like a Wankel rotor (a Reuleaux
  triangle). It is not a heraldic shield. The top edge is gently convex, the two sides are convex,
  and they meet in a rounded point at the bottom.
- **Rim.** Thin, bright silver/chrome.
- **Field.** Black, with a very fine woven, carbon-like texture that is visible only up close.
- **Red ring.** A thin red line, essentially circular (about 670 × 650 px in c067). It fills most of
  the field.
- **Lettering.** "SPIRIT" in white serif capitals runs straight across the top, inside the ring. A
  large italic "R" in brushed silver with a red outline sits in the middle; its left serif and its
  leg reach the ring on both sides. "RX-7" in bold white sans-serif sits below, inside the ring.

The brief's description is right on the colours and the layout. It needs two corrections: the
outline is a point-down rotor shape rather than a "shield", and the R is brushed silver with a red
outline.

**Proportions and size.** The badge is slightly wider than it is tall, width/height ≈ 1.08 [c067].
Against the repeater in [c066] and [c060] it measures about **65–72 mm wide × 60–68 mm tall**
(±15 %). The spec's 42 × 46 mm (F151-51-711) looks too small by roughly 1.5×, and its aspect is
reversed. The spec value is unconfirmed: no part drawing was found.

**Position.** The badge sits aft of the amber repeater with its centre at the same height (within a
few mm) [c060, c066, c118, c123]:

- Gap from the repeater's aft edge to the badge's front edge: about 45–50 mm.
- The badge's aft edge is about 85–90 mm ahead of the front door shut line.
- The badge sits over the rear half of the fender scoop, about 50 mm above the top of the scoop.
- Badge centre: about 585 mm aft of the front axle and about 560–570 mm above the ground [c060].
  This agrees with the spec (Y ≈ 0.562, X = +0.585 from mid-wheelbase, i.e. about 627 mm aft of the
  front axle) to within about 40 mm.

### Q2. JDM front plate on the Series 8 bumper

From [c046] (a real JDM plate) and [c056], [c057], [c059], [c053] (Mazda "RX-7" display plate in the
standard holder):

- **Centring.** The plate is centred on the car, directly under the Mazda emblem (within about
  15 mm).
- **Mount.** It is bolted to a raised, body-coloured rectangular plinth moulded into the bumper
  nose. The plinth edge shows above and around the plate. Two top bolts and a thin black frame are
  visible [c057].
- **Height.** The plate's top edge is roughly level with the lower edge of the bumper combination
  lamps. Its lower part (about 50 mm) overlaps the top centre of the large mouth opening, so the
  plate partly covers the upper middle of the mouth.
- **Comparison.** The US dealer plate on the BaT car [b1_04] sits on the same plinth. It is smaller
  (305 × 152 mm) and shows the plinth more.

### Q3. Windshield base, cowl, A-pillar and mirror

From [c063], [b1_06] (with an enlarged crop of the mirror area), [b1_04], [c132], [c057], [c009]:

- **A-pillar.** The outer face is painted body colour. A black ceramic band at the windshield edge
  runs up its forward side. The A-pillar foot lands at the rear corner of the hood, where the
  fender/door shut line begins and curves down and forward.
- **Wipers.** Two black arms park low along the windshield base. In profile only their top edges
  rise above the hood's trailing edge, about 870 mm above the ground; the hood rear edge is about
  810 mm (photogrammetry). In profile the parked blades span roughly 500–810 mm aft of the front
  axle [b1_06]. In front 3/4 views both arms lie almost flat along the base of the glass [b1_04,
  c132, c057].
- **Cowl.** The cowl panel/grille sits under the hood's trailing edge and is not visible in any kept
  photo. See "Not verified".
- **Mirror sail.** A matte-black triangular sail fills the front lower corner of the door glass. Its
  long edge runs along the A-pillar, and it carries a raised inner triangle moulding [c063]. The sail
  sits above a black rubber belt moulding that runs along the top of the door skin.
- **Mirror mount.** The mirror is not mounted on the sail. A round pedestal on the painted door skin,
  just below the belt moulding and slightly aft of the sail's lower rear corner, carries a
  swan-neck stalk that rises up and outboard. The body-colour, teardrop-shaped housing sits beside
  the lower front of the glass [c063, b1_06]. Mirror housing centre: about 1025 mm aft of the front
  axle and about 825 mm above the ground (photogrammetry).
- **Through the side glass.** Below and behind the mirror you see the top of the dashboard (grey on
  the BaT Type RS) and the top of the door trim [b1_06]. On the Spirit R Type A the red/black Recaro
  seat back fills the glass behind the sail [c063].
- **Belt line.** The bottom edge of the side glass is about 805 mm above the ground at mid-door
  (photogrammetry, b1_06). It is nearly horizontal and rises slightly toward the rear quarter.

### Q4. Side repeater size and position relative to the scoop

- **Lens.** Amber on the JDM cars photographed in Japan [c066, c060, c068, c009, c008, c050, c004,
  b1_04/b1_06]. It is a horizontal lozenge with rounded ends, about **95–107 mm long × 30–40 mm
  tall** (aspect about 3:1), from [b1_06] photogrammetry and [c060]/[c066]. The spec's 78 × 24 mm
  looks about 20–30 % too small. Clear lenses on [c117], [c123], [c126], [c053] are export or
  owner-fitted parts and are not the JDM factory finish.
- **Position.** Repeater centre: about 500 mm aft of the front axle and 540 mm above the ground
  [b1_06]. The Spirit R in [c060] gives 450 mm and 570 mm. The spec (X = +0.710 → 502 mm aft of the
  front axle, Y = 0.565) falls inside that range.
- **Relation to the scoop.** The repeater's front edge lines up with the scoop's front edge, and the
  repeater sits over the front half of the scoop. The badge, on Spirit R cars, sits over the rear
  half.
- **Scoop.** About 205–240 mm long and 210 mm tall. Its top is about 455 mm above the ground and its
  front edge about 440 mm aft of the front axle [b1_06, c060]. The throat is dark; the Australian
  car has a black diamond mesh in it [c118].
- **Front door shut line.** At repeater height it is about 740 mm aft of the front axle [b1_06].

### Q5. Overall dimensions and orthographic views

- **Dimensions.** For the 1999+ GF-FD3S: 4285 mm long × 1760 mm wide × 1230 mm tall, wheelbase
  2425 mm, tread 1460/1460 mm.
- **Sources.** These figures come from Japanese catalogue databases: GAZOO (Toyota),
  <https://gazoo.com/catalog/maker/MAZDA/RX7/199710/2502956/>; Motor-Fan,
  <https://car.motor-fan.jp/catalog/model/rx-7/grade/2502955>; plus goo-net and carsensor.
  Japanese Wikipedia gives the length history: 4295 mm (12/1991–8/1993), 4280 mm (8/1993–1/1999),
  4285 mm (1/1999–).
- **No Mazda-owned source found.** No Mazda page carrying these figures was found. The spec's
  citation of the 1998-12-15 Mazda press release could not be checked: the newsroom HTML has no
  dimension table.
- **Photo cross-check, [b1_06].** The wheel-centre spacing scales to 2425 mm. On that scale the roof
  is about 1190 mm high in the wheel plane, which fits 1230 mm once you allow for the roof sitting
  on the car's centreline, further from the camera. Front and rear overhangs split about 0.78 : 1.
  If the overhangs total 1860 mm (4285 − 2425), the front is about 815 mm and the rear about
  1045 mm. Those two figures are derived, not sourced.
- **Game-model cross-check.** Three RX-7 meshes recovered from racing games, from the
  repository owner's [carmodels](https://github.com/nicolas-found42/carmodels) collection, were
  read as geometry only (no textures) and kept outside this repository:
  - `vp_mzd_rx7_95.glb` (*Midnight Club: Los Angeles*): wheelbase 2443 mm. Scaled to 2425 mm, its
    overhangs are about 795 mm front and 1025 mm rear.
  - `rx7-fd-type-rb-enhanced-8x.glb` (*Gran Turismo*): wheelbase 2440 mm, overhangs about 795 mm
    front and 1060 mm rear.
  - `rx7-type-r-91-counterpart.glb` (*Gran Turismo 4*): front overhang about 840 mm, rear about
    1030 mm.

  All three agree with the photo split to within about 40 mm. They put the front overhang roughly
  130 mm shorter than the rear, which the procedural model's symmetric ±2.1425 m grid had missed.
  The roof (1190–1224 mm) and front fender crest (about 750 mm at 290 mm ahead of the front axle)
  agree with the model to within about 30 mm. These are game assets, not Mazda data. They were
  used only as a cross-check on the photo measurements.
- **Drawings.** No exterior orthographic drawing was found. The bodyshop manual pages in
  `drawings/` (pp. 15–22) give body-in-white datum points, such as front-body dimensions 1400, 1329,
  1505 and 1107 mm. They are useful for the structure but are not exterior views.

### Q6. Kouki taillights (1996–2002)

- **Lens colours.** The outer lamp of each three-lamp group is **amber**; the middle and inner lamps
  are **red**. This is clear in [c065] (left side close-up), [c062] (straight-on rear) and [c133],
  [c061], [b1_07]. The spec's claim (inner and middle red tail/brake, outer amber turn) is
  **confirmed** for the lens colours. The housing/lens is smoked dark grey on every Series 8 car seen,
  including the factory Brand Space car, so the smoked look is stock.
- **Functions.** The tail/brake/turn functions are inferred from lens colour: no lit or night photo
  was found. Which of the two red lamps carry the brake filament is not verified.
- **Reverse lamps.** These are the clear inboard segments of the two rectangular pods in the lower
  rear bumper. The outboard part of each pod is a red reflector. Both sides are identical [c062,
  c133, b1_07, c051, c017].
- **Other lamps.** The CHMSL is a thin red strip high in the centre garnish, between the taillights
  [c062, c076]. Red side reflectors sit on the rear bumper corners, about 575 mm aft of the rear axle
  and 470 mm above the ground [b1_06, b1_07].
- **Rear fog lamp.** None was identified on any JDM car examined [c062, c061, c051, c017, c003,
  c133, b1_07]. Both lower pods are the same, with no separate fog element. The JDM car may not have
  one. See "Not verified".

### Q7. Pop-up headlamps

- **Closed.** The lid lies **flush** with the surrounding fender/hood surface. It follows the fender
  crest, and only a crisp shut line shows, with no step [c056, c059, c060, c132, b1_04].
- **Raised.** The whole pod rotates up and forward. The body-colour lid becomes the top cap of a
  black, textured lamp housing; the rectangular lens faces forward below the cap [c057, c058].
- **Lens lower edge.** It sits **just above** the black bucket lip at the opening, roughly level with
  or slightly above the surrounding fender surface, never below it [c058, c057].
- **Rise.** In [c057] the visible pod, from the opening lip to the top of the lid cap, is about 1.5×
  the lens height. Scaled from the JDM display plate in the same photo, the top of the lid stands
  very roughly **200 mm (±30 %)** above the fender surface. This number is rough: no side photo with
  the lamps raised was found.

### Other measurements from the side profile (b1_06, photogrammetry)

- **Fuel door (left rear fender).** Diameter about 152 mm; the spec's Ø148 is consistent. Centre
  about 425 mm aft of the rear axle and about 645 mm above the ground. The spec (X = −1.665 → 452 mm
  aft of the rear axle, Y = 0.625) agrees within about 25 mm.

## Not verified

- **Badge size.** About 65–72 × 60–68 mm, from photos only. There is no part drawing, and the spec's
  42 × 46 mm conflicts with the photos.
- **Repeater lens size.** About 95–107 × 30–40 mm, from photos only.
- **Cowl.** Its shape and texture, the cowl grille under the hood's trailing edge, and the wiper
  pivot positions were not seen in any photo.
- **Lamp functions.** No lit or night photo was found, so brake vs. tail filament use in the two red
  taillamps is unconfirmed. The clear inner and amber outer elements of the front combination lamp
  [c064] are assumed to be position and turn.
- **JDM rear fog lamp.** Its location, and whether it was fitted at all, is unknown. None was visible
  on any JDM car.
- **Raised pop-up height.** The ~200 mm figure is a rough estimate from a 3/4 view.
- **Dimensions.** 4285/1760/1230/2425 is confirmed only by Japanese catalogue databases (GAZOO,
  Motor-Fan, goo-net, carsensor), not by a Mazda-owned document. The 815 / 1045 mm overhangs are
  derived from a photo.
- **Orthographic views.** No exterior orthographic drawing was found. Only body-in-white datums from
  the bodyshop manual are available.
- **Top view.** No true top or high view of a stock Series 8 was found. There is also no clean right
  profile and no stock rear 3/4 right other than the BaT car.
- **Factory status of some parts.** It is unconfirmed whether these are stock: the black mesh in the
  scoop [c118], the black front lip on [c132], the rear wiper on [c062]/[b1_07] (possibly an
  option), and the twin right-side exhaust tips on [c062]/[b1_07]. They look factory on the Brand
  Space car but are not documented.
