class Options():
    """Command-line options for train/train.py."""

    def init(self, parser):
        # data
        parser.add_argument('--train_dir', type=str, default='split_data/train', help='root of the training split')
        parser.add_argument('--val_dir', type=str, default='split_data/val', help='root of the validation split')
        parser.add_argument('--season', type=str, default='summer',
                            choices=['spring', 'summer', 'fall', 'winter'], help='SEN12MS-CR season')
        parser.add_argument('--train_workers', type=int, default=16, help='train dataloader workers')
        parser.add_argument('--eval_workers', type=int, default=16, help='validation dataloader workers')

        # optimisation
        parser.add_argument('--batch_size', type=int, default=2, help='batch size')
        parser.add_argument('--nepoch', type=int, default=250, help='training epochs')
        parser.add_argument('--optimizer', type=str, default='adamw', help='adam or adamw')
        parser.add_argument('--lr_initial', type=float, default=0.0001, help='initial learning rate')
        parser.add_argument('--weight_decay', type=float, default=0.05, help='weight decay')
        parser.add_argument('--warmup', action='store_true', default=False, help='gradual warmup + cosine schedule (default: StepLR)')
        parser.add_argument('--warmup_epochs', type=int, default=3, help='epochs for warmup')
        parser.add_argument('--gpu', type=str, default='0,1', help='CUDA_VISIBLE_DEVICES')
        parser.add_argument('--seed', type=int, default=1234, help='random seed')

        # checkpoints
        parser.add_argument('--save_dir', type=str, default='saved_models/', help='where checkpoints are written')
        parser.add_argument('--checkpoint', type=int, default=50, help='also save a checkpoint every N epochs')
        parser.add_argument('--resume', action='store_true', default=False, help='resume from --pretrain_weights')
        parser.add_argument('--pretrain_weights', type=str, default='saved_models/model_latest_full_summer_all.pth',
                            help='checkpoint to resume from')
        return parser
