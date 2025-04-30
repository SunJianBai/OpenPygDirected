from operators.base_operator import MessageOp


class IdentityMessageOp(MessageOp):
    def __init__(self):
        super(IdentityMessageOp, self).__init__()
        self.aggr_type = "identity"

    def combine(self, feat_list):
        return feat_list
