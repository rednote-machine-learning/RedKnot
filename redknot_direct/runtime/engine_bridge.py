"""Native scheduling adapter for single-request-per-rank execution."""


class NativeEnginePort:
    """Copy borrowed native output scalars before the next engine step."""

    def __init__(self, engine, *, output_api=None, array_factory=None, params_factory=None):
        if output_api is None:
            from deepinfer._C.engine import RequestOutput

            output_api = RequestOutput
        if array_factory is None:
            import numpy as np

            array_factory = lambda ids: np.asarray(ids, dtype=np.int32)
        if params_factory is None:
            from deepinfer.sampling_params import SamplingParams

            params_factory = SamplingParams
        self.engine, self.output_api = engine, output_api
        self.array_factory, self.params_factory = array_factory, params_factory

    def has_unfinished(self):
        # Native implementation performs an all-rank collective; call on all ranks.
        return self.engine.has_unfinished_requests()

    def advance(self, unfinished):
        pointers = self.engine.step() if unfinished else self.engine.flush_inflight_reqs()
        api = self.output_api
        return [
            dict(
                request_id=api.get_request_id(p),
                token_id=api.get_token_id(p),
                prompt_len=api.get_prompt_len(p),
                finished=api.get_finished(p),
                finish_reason=api.get_finish_reason(p),
                logprob=api.get_token_logprobs(p),
            )
            for p in pointers.tolist()
        ]
