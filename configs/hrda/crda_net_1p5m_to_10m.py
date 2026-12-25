from os import getenv

_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/models/daformer_sepaspp_mitb5.py',
    '../_base_/uda/dacs_a999_fdthings.py',
    '../_base_/schedules/adamw.py',
    '../_base_/schedules/poly10warm.py',
]

custom_imports = dict(
    imports=[
        'mmseg.datasets.pipelines.loading_tif',
        'mmseg.datasets.channel',
        'mmseg.models.losses.ce_dice_loss',
    ],
    allow_failed_imports=False,
)

data_root = getenv('CRDA_DATA_ROOT', 'data/crda_net')
crop_size = (512, 512)

model = dict(
    type='HRDAEncoderDecoder',
    pretrained=getenv('CRDA_MIT_B5', 'pretrained/mit_b5.pth'),
    decode_head=dict(
        type='HRDAHead',
        single_scale_head='DAFormerHead',
        attention_classwise=True,
        hr_loss_weight=0.1,
        num_classes=2,
        decoder_params=dict(
            use_simam=True,
            simam_e_lambda=1e-4,
            simam_res_scale=0.25,
            use_tmr=True,
            tmr_alpha=0.1,
            tmr_cfg=dict(kernels=(3, 3, 3), upsample=False),
        ),
        loss_decode=dict(
            _delete_=True,
            type='CEDiceLoss',
            ce_weight=0.8,
            dice_weight=0.2,
            dice_class=1,
            ignore_index=255,
            loss_name='loss_ce_dice',
        ),
    ),
    scales=[1, 0.5],
    hr_crop_size=(256, 256),
    feature_scale=0.5,
    crop_coord_divisible=8,
    hr_slide_inference=True,
    test_cfg=dict(
        mode='slide', batched_slide=True, stride=(256, 256), crop_size=crop_size,
    ),
)

img_norm_cfg = dict(mean=[0., 0., 0.], std=[1., 1., 1.], to_rgb=False)
train_transforms = [
    dict(type='RandomFlip', prob=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
]
source_train_pipeline = [
    dict(type='LoadTiffImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    *train_transforms,
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
target_train_pipeline = [
    dict(type='LoadTiffImageFromFile'),
    dict(type='RandomCrop', crop_size=crop_size),
    *train_transforms,
    dict(type='Collect', keys=['img']),
]
test_pipeline = [
    dict(type='LoadTiffImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=crop_size,
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=False),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ],
    ),
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    persistent_workers=False,
    train=dict(
        type='UDADataset',
        source=dict(
            type='ChannelDataset',
            data_root=data_root,
            img_dir='',
            ann_dir='',
            pipeline=source_train_pipeline,
        ),
        target=dict(
            type='ChannelDataset',
            data_root=data_root,
            img_dir='',
            pipeline=target_train_pipeline,
        ),
    ),
    val=dict(
        type='ChannelDataset',
        data_root=data_root,
        img_dir='',
        ann_dir='',
        pipeline=test_pipeline,
    ),
    test=dict(
        type='ChannelDataset',
        data_root=data_root,
        img_dir='',
        ann_dir='',
        pipeline=test_pipeline,
    ),
)

uda = dict(
    imnet_feature_dist_lambda=0.0,
    imnet_feature_dist_classes=None,
    imnet_feature_dist_scale_min_ratio=None,
)
optimizer_config = None
runner = dict(type='IterBasedRunner', max_iters=20000)
checkpoint_config = dict(by_epoch=False, interval=2000, max_keep_ckpts=5)
evaluation = dict(
    interval=2000, metric='mIoU', pre_eval=True, save_best='mIoU', rule='greater',
)
work_dir = ''

del getenv
