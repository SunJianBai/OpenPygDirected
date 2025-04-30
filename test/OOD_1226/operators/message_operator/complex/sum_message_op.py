from operators.base_operator import ComplexMessageOp


class ComplexSumMessageOp(ComplexMessageOp):
    def __init__(self, start, end):
        super(ComplexSumMessageOp, self).__init__(start, end)
        self.aggr_type = "sum"
    
    def combine(self, real_feat_list, imag_feat_list):
        return sum(real_feat_list[self.start:self.end]), sum(imag_feat_list[self.start:self.end])
