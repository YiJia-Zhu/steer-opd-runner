Frozen OPD training questions (1024, seed 42)

This is the question subset used for Vanilla OPD and dynamic Steer-OPD.
It preserves the original 100 questions and adds 924 mathematics questions.
The packaged JSON files are byte-for-byte copies of the frozen training inputs.

questions_source.json contains the questions and their identifiers. Its answer
field is a placeholder set to "0" and is not used as a training label.
train_ids.json records the ordered membership and the SHA-256 of the source.

For a new OPD run with these files, set input_data_dir in its OPD config to
data/opd/n1024_all_train_seed42_v1.

Source dataset: OpenThoughts3-1.2M by the OpenThoughts team.
https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M
Paper: https://arxiv.org/abs/2506.04178
License: Apache License 2.0 (see LICENSE).
