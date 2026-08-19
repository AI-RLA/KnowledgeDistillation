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
            custom_species_list=config.mapping.values(),
            top_k=None,
            default_confidence_threshold=None,
            batch_size=config.batch_size,
            n_workers=config.n_workers,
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

        logging.info("Calling Birdnet Encode")
        embeddings = self.model.encode_arrays(audio_batch, batch_size=config.batch_size, n_workers=config.n_workers)
        # extract numpy array
        embeddings = embeddings.embeddings

        return logits, embeddings

if __name__ == "__main__":
    from dataloader import BirdCallDataset
    from torch.utils.data import DataLoader
    import numpy as np
    
    # set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    logging.info("Start | Compute Logits and Embeddings of BirdNet")

    # intantiate teacher net
    logging.info("Creating Teacher Model Instance")
    teachernet = TeacherModel()

    logging.info("Creating Dataset Instance")
    dataset = BirdCallDataset()
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.n_workers,
        collate_fn=BirdCallDataset.collate_fn,
    )
    dataset_len = len(dataset)
    logging.info(f"Size of Dataset {dataset_len}")

    # create holder numpy array
    logits_holder = np.zeros((dataset_len, config.n_classes), dtype=np.float32)
    embeddings_holder = np.zeros((dataset_len, 1, config.embedding_dim), dtype=np.float32)

    for idx, batch in enumerate(loader):
        audio_batch = batch["audio"]

        logging.info("Forward Pass to Teacher Net")
        logits, embeddings = teachernet.forward(audio_batch)

        start_index = idx * config.batch_size
        end_index = start_index + config.batch_size

        logits_holder[ start_index : end_index ] = logits
        embeddings_holder[ start_index : end_index ] = embeddings

    logging.info("Saving Logits to Disk")
    np.save("teacher_logits", logits_holder)

    logging.info("Saving Embeddings to Disk")
    np.save("teacher_embeddings", embeddings_holder)

    logging.info("Finished")