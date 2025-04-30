from operators.base_operator import ComplexMessageOp


class ComplexLastMessageOp(ComplexMessageOp):
    def __init__(self):
        super(ComplexLastMessageOp, self).__init__()
        self.aggr_type = "last"

    def combine(self, real_feat_list, imag_feat_list):
        return real_feat_list[-1], imag_feat_list[-1]
