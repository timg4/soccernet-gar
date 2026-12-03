"""Inference with exactly the same G07 topology as training."""
def infer(config,manifest,tables,mode,model,classes,device):
    from opponent_experiment import probabilities
    ids,probs=probabilities(config,manifest,tables,model,classes,device,mode)
    return {'data':[dict(id=str(sid),labels={'action':dict(label=classes[int(k)],confidence=float(p))}) for sid,k,p in zip(ids,probs.argmax(1),probs.max(1))]}
