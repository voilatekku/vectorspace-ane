Before running this module:

1. Check if HF config.json has supported architecture
2. Clone HF repo, which will be <hf_model_path>


Running this module:

1. First, run this
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

2. Then you need to change a line in coremltools.
Search up
    if list(shape) not in shapes_added_so_far:
Change this to
    if True:

3. Then
    python convertScript.py <save_path> <hf_model_path> <convert_model> <divide_to>
    python convertScript.py "<VOLUME>/finalTest" "<VOLUME>/torchModels/Qwen3-0.6B" "qwen3" "4"
It will (try) not to print anything to console when process. When its done, it will print 
    VSDone
to console.

After running this module:
1. Copy tokenizer.json from HF directory to <save_path> directory.