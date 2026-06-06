import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_loss_points(loss_points_training, loss_point_validation, interimloss_point=None,
                     output_dir=".",
                     filename_training='lossPlotTraining.png',
                     filename_validation='lossPlotValidation.png'):
    '''
    Function that takes in arrays of training and validation loss values, as well as interim loss points,
    and exports plots as PNG images and stores the data as CSV files in output_dir.

    Parameters:
    - loss_points_training: List of training loss values over epochs
    - loss_point_validation: List of validation loss values over epochs
    - interimloss_point: List of interim loss values to track mid-epoch performance
    - output_dir: Directory where all files will be saved (default: current directory)
    - filename_training: File name for the training loss plot (default: 'lossPlotTraining.png')
    - filename_validation: File name for the validation loss plot (default: 'lossPlotValidation.png')
    '''

    os.makedirs(output_dir, exist_ok=True)

    # Training loss plot
    plt.figure()
    plt.plot(loss_points_training, marker='o', linestyle='-', label='Training Loss')
    plt.title('Loss over Training Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Function Value (Training)')
    plt.savefig(os.path.join(output_dir, filename_training))
    plt.close()

    # Validation loss plot
    plt.figure()
    plt.plot(loss_point_validation, marker='o', linestyle='-', label='Validation Loss')
    plt.title('Loss over Validation Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Function Value (Validation)')
    plt.savefig(os.path.join(output_dir, filename_validation))
    plt.close()

    # CSV file paths
    filename_training_csv = os.path.join(output_dir, "training_loss_graph_data.csv")
    filename_validation_csv = os.path.join(output_dir, "validation_loss_graph_data.csv")
    filename_interimlosses_csv = os.path.join(output_dir, "interimlosses_for_Rickman.csv")

    # Save training and validation loss data to CSV
    df_training_loss_point = pd.DataFrame(loss_points_training, columns=['Epochs'])
    df_validation_loss_point = pd.DataFrame(loss_point_validation, columns=['Epochs'])

    df_training_loss_point.to_csv(filename_training_csv, index=False)
    df_validation_loss_point.to_csv(filename_validation_csv, index=False)

    # Save interim losses data to CSV if provided
    if interimloss_point is not None:
        df_interimloss_for_Rickman = pd.DataFrame(interimloss_point, columns=['Epochs', 'Interim Loss'])
        df_interimloss_for_Rickman.to_csv(filename_interimlosses_csv, index=False)

    print(f"Loss plots and CSV files have been saved in {output_dir}.")

