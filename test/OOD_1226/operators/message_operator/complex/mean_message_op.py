from operators.base_operator import ComplexMessageOp


class ComplexMeanMessageOp(ComplexMessageOp):
    def __init__(self, start, end):
        super(ComplexMeanMessageOp, self).__init__(start, end)
        self.aggr_type = "mean"

    def combine(self, real_feat_list, imag_feat_list):
        return sum(real_feat_list[self.start:self.end]) / (self.end - self.start), sum(imag_feat_list[self.start:self.end]) / (self.end - self.start)
