"""Fine-tune GLiNER on our labeled funding sentences."""

from .sentences import to_gliner_format


def to_training_data(model, examples):
    """Convert examples to GLiNER format, dropping any whose entities don't line up with words."""
    converted = [to_gliner_format(ex, model.data_processor.words_splitter) for ex in examples]
    return [c for c in converted if c is not None]


def fine_tune(model, train_examples, val_examples, output_dir="models/gliner_funding",
              epochs=2, learning_rate=1e-5, batch_size=8, seed=42):
    """Train the model for a few passes over the training sentences.

    Returns the trainer, whose .state.log_history holds the training and validation loss.
    """
    train_data = to_training_data(model, train_examples)
    val_data = to_training_data(model, val_examples)
    args = model.create_training_args(
        output_dir=output_dir,
        learning_rate=learning_rate,
        others_lr=learning_rate * 5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        max_steps=-1,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        dataloader_num_workers=0,
        seed=seed,
    )
    trainer = model.train_model(train_dataset=train_data, eval_dataset=val_data, training_args=args)
    return trainer, len(train_data), len(val_data)
