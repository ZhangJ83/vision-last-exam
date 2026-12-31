# Trace a neurite through serial sections

The 24 grayscale electron micrographs in `/workspace/assets/`, from `s_00.png` through `s_23.png`, are consecutive sections in a common pixel grid. In `s_00.png`, pixel **(458, 644)** lies inside one neurite. Follow that same neurite in three dimensions through the stack and select one pixel well inside it in `s_23.png`. A neurite may extend within a section as well as across sections. The target has a single connected profile in the final section.

Coordinates are zero-based (x, y) from the top left. x increases rightward and y downward. Both coordinates must be integers from 0 through 991 inclusive.

Write only the following JSON object to `/workspace/answer.json`, replacing the placeholders with integers.

```
{"end_xy": [<x>, <y>]}
```

Reward is 1 exactly when the indicated pixel belongs to the target's expert segmentation on the last section. Any pixel assigned that label counts, including internal organelles. There is no extra distance tolerance or rounding. All other answers score 0, including missing files, invalid JSON, duplicate or extra keys, or values of the wrong type.
