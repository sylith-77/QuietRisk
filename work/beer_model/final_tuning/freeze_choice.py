"""Audit candidate selection against approved primary metric, before outer access."""
import json
import train_stage1 as stage

path=stage.ROOT/'model_decision_before_outer_validation.json'
old=json.loads(path.read_text(encoding='utf-8'))
audit={'issue':'Initial implementation added an unapproved requirement that RF beat LR separately on BOTH folds, even when mean gain clearly differed.',
       'resolution':'Use approved priority: mean unique gain first; simplicity only for small mean gaps. No training or outer outcomes used.',
       'previous_internal_decision':old,'outer_confirmation_exists':(stage.APP/'beer_artifacts/outer_confirmation.csv').exists()}
assert audit['outer_confirmation_exists'] is False
selected,reason=stage.choose_candidates(old['best_LR'],old['best_RF'])
old['selected'],old['reason']=selected,reason
old['internal_both_folds_nonnegative']=selected['min_fold_delta']>=0
stage.dump(stage.ROOT/'selection_implementation_audit.json',audit)
stage.dump(path,old)
manifest_path=stage.ROOT/'stage1_manifest.json'
manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
manifest['decision']=old
stage.dump(manifest_path,manifest)
print('Choice frozen before outer confirmation:',selected['family'],selected['condition'],reason)
