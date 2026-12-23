"""Clone control with the same V2 source/hook/actor audit as no-clone."""
from .local_single_cpu_packet_no_clone import CpuPacketNoCloneObserver


class CpuPacketAuditedCloneObserver(CpuPacketNoCloneObserver):
    """Same source checks, E0 markers and stream accounting; clone value."""
    def _hold(self,tensor):
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.device.index not in (None,0) or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size']) or not tensor.is_contiguous()):
            raise RuntimeError('Expected one contiguous native BF16 CUDA branch vector')
        nbytes=tensor.numel()*tensor.element_size()
        if tensor.storage_offset()!=0 or tensor.untyped_storage().nbytes()!=nbytes:
            raise RuntimeError('Views of larger or offset storage are not reviewed for audited clone')
        value=tensor.detach().clone()
        value.record_stream(self.prediction_stream)
        if self.audit_snapshots:
            self.audit_pairs.append((self.step,value,value.clone()))
        return value,nbytes
