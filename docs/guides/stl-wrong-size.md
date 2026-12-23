---
title: STL opens in the wrong size
search: "STL wrong size? Convert inches to mm and fix the scale"
description: Your STL opens tiny or huge because the file does not store its unit. How to tell which unit it was made in, the right scale factors, and a free tool to fix it.
order: 24
for: files
---

An STL holds numbers without a unit. A part that is 2 inches wide is stored as "2", and a slicer reads that as 2 millimetres. The model is fine, only the unit is missing.

**The quick fix:** open the file in [Units and origin](https://crater.uverse.dev/tools/convert-units/), choose the unit it was drawn in, and save it in millimetres. It is free, runs in your browser, and your file is not uploaded.

## Which unit was it?

Compare the size the slicer shows with the size you expect.

| The model opens | It was made in | Scale it by |
| --- | --- | --- |
| 25.4 times too small | inches | 25.4 (2,540%) |
| 10 times too small | centimetres | 10 (1,000%) |
| 1,000 times too small | metres | 1,000 (100,000%) |
| 25.4 times too large | millimetres, read as inches | 0.03937 (3.937%) |

Blender works in metres by default, so models from there often open 1,000 times too small.

## Step by step

1. Open [Units and origin](https://crater.uverse.dev/tools/convert-units/) and drop your model on it. The page guesses the unit from the size.
2. Check **Drawn in**, and leave **Change to** on millimetres.
3. If you know one measurement, type it under **Size**. The other two follow.
4. Save.

## The model is far away or off the plate

Then its zero point is somewhere else. On the same page, set **Origin** to **Bottom**: the model stands on the ground, centred over zero.

## Prevent it next time

Export in millimetres where your program lets you choose. OBJ and PLY do not store a unit either; GLB is always in metres.
