# Results summary

This summary is generated from saved prediction files.

| model | accuracy_mean | accuracy_std | macro_precision_mean | macro_precision_std | macro_recall_mean | macro_recall_std | macro_f1_mean | macro_f1_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| attention_xlm-roberta-base | 0.3714 | 0.0265 | 0.3717 | 0.0097 | 0.3702 | 0.0081 | 0.3568 | 0.0292 |
| concat_xlm-roberta-base | 0.3784 | 0.0078 | 0.3659 | 0.0038 | 0.3651 | 0.0045 | 0.3613 | 0.0077 |
| image_xlm-roberta-base | 0.3775 | 0.0121 | 0.3621 | 0.0109 | 0.3588 | 0.0119 | 0.3585 | 0.0126 |
| text_xlm-roberta-base | 0.3978 | 0.0211 | 0.3898 | 0.0162 | 0.3896 | 0.0152 | 0.3847 | 0.0093 |

Saved error-example figures: 15

## Disagreement subset

| accuracy | macro_precision | macro_recall | macro_f1 | source_text_run | run | rows |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3609 | 0.3575 | 0.3545 | 0.3501 | text_xlm-roberta-base_seed0 | attention_xlm-roberta-base_seed0 | 593 |
| 0.3153 | 0.3425 | 0.3364 | 0.2941 | text_xlm-roberta-base_seed0 | attention_xlm-roberta-base_seed1 | 593 |
| 0.3642 | 0.3470 | 0.3462 | 0.3458 | text_xlm-roberta-base_seed0 | attention_xlm-roberta-base_seed2 | 593 |
| 0.3390 | 0.3305 | 0.3335 | 0.3263 | text_xlm-roberta-base_seed0 | concat_xlm-roberta-base_seed0 | 593 |
| 0.3575 | 0.3471 | 0.3482 | 0.3473 | text_xlm-roberta-base_seed0 | concat_xlm-roberta-base_seed1 | 593 |
| 0.3508 | 0.3300 | 0.3316 | 0.3286 | text_xlm-roberta-base_seed0 | concat_xlm-roberta-base_seed2 | 593 |
| 0.3288 | 0.3185 | 0.3194 | 0.3177 | text_xlm-roberta-base_seed0 | image_xlm-roberta-base_seed0 | 593 |
| 0.3609 | 0.3512 | 0.3483 | 0.3474 | text_xlm-roberta-base_seed0 | image_xlm-roberta-base_seed1 | 593 |
| 0.3406 | 0.3208 | 0.3213 | 0.3153 | text_xlm-roberta-base_seed0 | image_xlm-roberta-base_seed2 | 593 |
| 0.3912 | 0.3737 | 0.3858 | 0.3702 | text_xlm-roberta-base_seed0 | text_xlm-roberta-base_seed0 | 593 |
| 0.3727 | 0.3674 | 0.3682 | 0.3676 | text_xlm-roberta-base_seed0 | text_xlm-roberta-base_seed1 | 593 |
| 0.3710 | 0.3748 | 0.3844 | 0.3717 | text_xlm-roberta-base_seed0 | text_xlm-roberta-base_seed2 | 593 |
| 0.3650 | 0.3560 | 0.3565 | 0.3518 | text_xlm-roberta-base_seed1 | attention_xlm-roberta-base_seed0 | 622 |
| 0.3376 | 0.3746 | 0.3643 | 0.3203 | text_xlm-roberta-base_seed1 | attention_xlm-roberta-base_seed1 | 622 |
| 0.3810 | 0.3636 | 0.3626 | 0.3623 | text_xlm-roberta-base_seed1 | attention_xlm-roberta-base_seed2 | 622 |
| 0.3569 | 0.3527 | 0.3500 | 0.3400 | text_xlm-roberta-base_seed1 | concat_xlm-roberta-base_seed0 | 622 |
| 0.3682 | 0.3541 | 0.3556 | 0.3534 | text_xlm-roberta-base_seed1 | concat_xlm-roberta-base_seed1 | 622 |
| 0.3666 | 0.3467 | 0.3472 | 0.3458 | text_xlm-roberta-base_seed1 | concat_xlm-roberta-base_seed2 | 622 |
| 0.3666 | 0.3493 | 0.3488 | 0.3487 | text_xlm-roberta-base_seed1 | image_xlm-roberta-base_seed0 | 622 |
| 0.3617 | 0.3478 | 0.3465 | 0.3457 | text_xlm-roberta-base_seed1 | image_xlm-roberta-base_seed1 | 622 |
| 0.3473 | 0.3345 | 0.3302 | 0.3287 | text_xlm-roberta-base_seed1 | image_xlm-roberta-base_seed2 | 622 |
| 0.4132 | 0.3940 | 0.3965 | 0.3852 | text_xlm-roberta-base_seed1 | text_xlm-roberta-base_seed0 | 622 |
| 0.3730 | 0.3653 | 0.3655 | 0.3648 | text_xlm-roberta-base_seed1 | text_xlm-roberta-base_seed1 | 622 |
| 0.3714 | 0.3755 | 0.3813 | 0.3709 | text_xlm-roberta-base_seed1 | text_xlm-roberta-base_seed2 | 622 |
| 0.3620 | 0.3573 | 0.3564 | 0.3533 | text_xlm-roberta-base_seed2 | attention_xlm-roberta-base_seed0 | 627 |
| 0.3429 | 0.3685 | 0.3667 | 0.3261 | text_xlm-roberta-base_seed2 | attention_xlm-roberta-base_seed1 | 627 |
| 0.3796 | 0.3620 | 0.3590 | 0.3589 | text_xlm-roberta-base_seed2 | attention_xlm-roberta-base_seed2 | 627 |
| 0.3589 | 0.3523 | 0.3498 | 0.3382 | text_xlm-roberta-base_seed2 | concat_xlm-roberta-base_seed0 | 627 |
| 0.3684 | 0.3493 | 0.3515 | 0.3477 | text_xlm-roberta-base_seed2 | concat_xlm-roberta-base_seed1 | 627 |
| 0.3732 | 0.3535 | 0.3520 | 0.3509 | text_xlm-roberta-base_seed2 | concat_xlm-roberta-base_seed2 | 627 |
| 0.3716 | 0.3495 | 0.3478 | 0.3470 | text_xlm-roberta-base_seed2 | image_xlm-roberta-base_seed0 | 627 |
| 0.3732 | 0.3573 | 0.3539 | 0.3536 | text_xlm-roberta-base_seed2 | image_xlm-roberta-base_seed1 | 627 |
| 0.3413 | 0.3233 | 0.3205 | 0.3175 | text_xlm-roberta-base_seed2 | image_xlm-roberta-base_seed2 | 627 |
| 0.4115 | 0.3964 | 0.3999 | 0.3818 | text_xlm-roberta-base_seed2 | text_xlm-roberta-base_seed0 | 627 |
| 0.3828 | 0.3747 | 0.3750 | 0.3748 | text_xlm-roberta-base_seed2 | text_xlm-roberta-base_seed1 | 627 |
| 0.3732 | 0.3761 | 0.3853 | 0.3732 | text_xlm-roberta-base_seed2 | text_xlm-roberta-base_seed2 | 627 |
