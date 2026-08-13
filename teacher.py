import config
import logging
import birdnet


class TeacherModel:
    def __init__(self):
        logging.info("Loading Teacher Model")
        # load birdnet and allocate tensors
        # self.interpreter = tf.lite.Interpreter(config.birdnet_weights)
        # self.interpreter.resize_tensor_input(0, [config.batch_size, 144000]) # reshape to batch size
        # self.interpreter.allocate_tensors()

        self.model = birdnet.load("acoustic", "3.0", "onnx")

    def forward(self, audio_batch):
        logging.info("Running Teacher Forward Function")
        # pass audio through teacher
        # self.interpreter.set_tensor(0, audio_batch)
        # self.interpreter.invoke()
        # teacher_logits = self.interpreter.get_tensor(546)

        logging.info("Calling Birdnet Predict")
        predictions = self.model.predict_arrays(
            audio_batch,
            apply_sigmoid=False,
            # , custom_species_list=config.mapping.values()
            top_k=None,
            default_confidence_threshold=None,
        )

        logits_df = predictions.to_dataframe()
        # extract the logits for the target species
        species_order = list(config.mapping.values())
        logits_df = logits_df[logits_df.species_name.isin(species_order)]

        # the different inputs are different rows, we need a list of tensors where each row is a different row
        pivoted = logits_df.pivot_table(index="input", columns="species_name", values="confidence")
        pivoted = pivoted.reindex(index=range(len(audio_batch)), columns=species_order)
        logits = pivoted.values
        # need to make a copy to avoid an error of negative strides
        logits = logits.copy()

        # logging.info("Calling Birdnet Encode")
        # embeddings = self.model.encode_arrays(audio_batch)
        embeddings = None

        return logits, embeddings
