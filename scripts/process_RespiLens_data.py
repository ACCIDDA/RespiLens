"""Pull/process all data required for RespiLens"""

import argparse
import logging
import pandas as pd
import sys
from pathlib import Path
from hubdata import connect_hub


from processors import FlusightDataProcessor, RSVDataProcessor, COVIDDataProcessor, FluMetrocastDataProcessor
from nhsn_data_processor import NHSNDataProcessor
from nssp_data_processor import NSSPDataProcessor
from forecastchecker_fetch import forecastchecker_fetch
from evaluation_scores import build_evaluation_files
from model_info import read_model_info
from helper import save_json_file, hubverse_df_preprocessor, clean_nan_values, read_time_series

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SCRIPT_LOCATION = Path(__file__).resolve().parent
LOCATIONS_DATA = pd.read_csv(SCRIPT_LOCATION / "locations.csv")


def add_model_info(processor, hub_path: str) -> None:
    metadata = processor.output_dict["metadata.json"]
    metadata["model_info"] = read_model_info(hub_path, metadata["models"])


def save_evaluation(folder: str, hub, target_data: pd.DataFrame, output_path: str, locations_data=None) -> None:
    logger.info("Scoring forecasts...")
    for filename, contents in build_evaluation_files(folder, hub, target_data, locations_data).items():
        save_json_file(
            pathogen=folder,
            output_path=output_path,
            output_filename=filename,
            file_contents=contents,
            overwrite=True,
        )


def main():
    """
    Main execution function
    """
    parser = argparse.ArgumentParser(description = 'Pull/process all data required for RespiLens.')
    parser.add_argument("--output-path",
                        type=str,
                        required=True,
                        help="Absolute path where you want to save data do.")
    parser.add_argument("--flusight-hub-path",
                        type=str,
                        required=False,
                        help="Absolute path to local clone of FluSight forecast repo.")
    parser.add_argument("--rsv-hub-path",
                        type=str,
                        required=False,
                        help="Absolute path to local clone of RSV forecast repo.")
    parser.add_argument("--covid-hub-path",
                        type=str,
                        required=False,
                        help="Absolute path to local clone of COVID19 forecast repo.")
    parser.add_argument("--flu-metrocast-hub-path",
                        type=str,
                        required=False,
                        help="Absolute path to local clone of flu-metrocast repo.")
    parser.add_argument("--NHSN",
                        action='store_true',
                        required=False,
                        help="If set, pull NHSN data.") 
    parser.add_argument("--NSSP",
                        action='store_true',
                        required=False,
                        help="If set, pull NSSP data.")
    args = parser.parse_args()

    if not (args.flusight_hub_path or args.rsv_hub_path or args.covid_hub_path or args.NHSN or args.flu_metrocast_hub_path or args.NSSP):
        print("🛑 No hub paths, NSSP or NHSN flag provided 🛑, so no data will be fetched.")
        print("Please re-run script with hub path(s) specified or other flag set.")
        sys.exit(1)

    logger.info("Beginning conversion process...")

    if args.flusight_hub_path:
        # Use HubdataPy to get all Flusight data in one df
        logger.info("Establishing connection to local FluSight repository...")
        flu_hub_conn = connect_hub(args.flusight_hub_path)
        logger.info("Success ✅")
        logger.info("Collecting data from FluSight repo...")
        flu_hubverse_df = clean_nan_values(hubverse_df_preprocessor(
            flu_hub_conn.to_table().to_pandas(), filter_nowcasts=False, tasks=flu_hub_conn.tasks
        ))
        flu_target_data = read_time_series(args.flusight_hub_path)
        logger.info("Success ✅")
        # Initialize converter object
        flu_processor_object = FlusightDataProcessor(
            data=flu_hubverse_df,
            locations_data=LOCATIONS_DATA,
            target_data=flu_target_data,
        )
        add_model_info(flu_processor_object, args.flusight_hub_path)
        # Iteratively save output files
        logger.info("Saving flu JSON files...")
        for filename, contents in flu_processor_object.output_dict.items():
            save_json_file(
                pathogen='flusight',
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True
            )
        save_evaluation("flusight", flu_hub_conn, flu_target_data, args.output_path, LOCATIONS_DATA)
        logger.info("Fetching documents for Forecast Checker...")
        forecastchecker_fetch(hub_path=args.flusight_hub_path, folder_name="flusight", output_path=args.output_path)
        logger.info("Success ✅")
        # Free this hub's tables: all hubs together don't fit in the CI runner's memory
        del flu_hub_conn, flu_hubverse_df, flu_target_data, flu_processor_object, contents

    
    if args.rsv_hub_path:
        # Use HubdataPy to get all RSV data in one df
        logger.info("Establishing connection to local RSV repository...")
        rsv_hub_conn = connect_hub(args.rsv_hub_path)
        logger.info("Success ✅")
        logger.info("Collecting data from RSV repo...")
        rsv_hubverse_df = clean_nan_values(hubverse_df_preprocessor(
            rsv_hub_conn.to_table().to_pandas(), filter_nowcasts=False, tasks=rsv_hub_conn.tasks
        ))
        rsv_target_data = read_time_series(args.rsv_hub_path)
        logger.info("Success ✅")
        # Initialize converter object
        rsv_processor_object = RSVDataProcessor(
            data=rsv_hubverse_df,
            locations_data=LOCATIONS_DATA,
            target_data=rsv_target_data,
        )
        add_model_info(rsv_processor_object, args.rsv_hub_path)
        # Iteratively save output files
        logger.info("Saving RSV JSON files...")
        for filename, contents in rsv_processor_object.output_dict.items():
            save_json_file(
                pathogen='rsvforecasthub',
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True
            )
        save_evaluation("rsvforecasthub", rsv_hub_conn, rsv_target_data, args.output_path, LOCATIONS_DATA)
        logger.info("Fetching documents for Forecast Checker...")
        forecastchecker_fetch(hub_path=args.rsv_hub_path, folder_name="rsvforecasthub", output_path=args.output_path)
        logger.info("Success ✅")
        del rsv_hub_conn, rsv_hubverse_df, rsv_target_data, rsv_processor_object, contents
    
    if args.covid_hub_path:
        # Use HubdataPy to get all covid19 data in one df
        logger.info("Establishing connection to local covid19 repository...")
        covid_hub_conn = connect_hub(args.covid_hub_path)
        logger.info("Success ✅")
        logger.info("Collecting data from covid19 repo...")
        covid_hubverse_df = clean_nan_values(hubverse_df_preprocessor(
            covid_hub_conn.to_table().to_pandas(), filter_nowcasts=False, tasks=covid_hub_conn.tasks
        ))
        covid_target_data = read_time_series(args.covid_hub_path)
        logger.info("Success ✅")
        # Initialize converter object
        covid_processor_object = COVIDDataProcessor(
            data=covid_hubverse_df,
            locations_data=LOCATIONS_DATA,
            target_data=covid_target_data,
        )
        add_model_info(covid_processor_object, args.covid_hub_path)
        # Iteratively save output files
        logger.info("Saving covid19 JSON files...")
        for filename, contents in covid_processor_object.output_dict.items():
            save_json_file(
                pathogen='covid19forecasthub',
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True
            )
        save_evaluation("covid19forecasthub", covid_hub_conn, covid_target_data, args.output_path, LOCATIONS_DATA)
        logger.info("Fetching documents for Forecast Checker...")
        forecastchecker_fetch(hub_path=args.covid_hub_path, folder_name="covid19forecasthub", output_path=args.output_path)
        logger.info("Success ✅")
        del covid_hub_conn, covid_hubverse_df, covid_target_data, covid_processor_object, contents
    
    if args.flu_metrocast_hub_path:
        # Use HubdataPy to get all flu-metrocast data in one df
        logger.info("Establishing connection to local flu metrocast repository...")
        flu_metrocast_hub_conn = connect_hub(args.flu_metrocast_hub_path)
        logger.info("Success ✅")
        logger.info("Collecting data from flu metrocast repo...")
        flu_metrocast_raw_df = flu_metrocast_hub_conn.to_table().to_pandas()
        flu_metrocast_hubverse_df = clean_nan_values(hubverse_df_preprocessor(
            flu_metrocast_raw_df, filter_nowcasts=False, tasks=flu_metrocast_hub_conn.tasks
        ))
        flu_metrocast_locations_data = clean_nan_values(pd.read_csv(Path(args.flu_metrocast_hub_path) / 'auxiliary-data/locations.csv')) # DEP: metrocast still pulls hub locations.csv
        flu_metrocast_target_data = read_time_series(args.flu_metrocast_hub_path)
        logger.info("Success ✅")
        # Initialize converter object
        flu_metrocast_processor_object = FluMetrocastDataProcessor(
            data=flu_metrocast_hubverse_df,
            locations_data=flu_metrocast_locations_data,
            target_data=flu_metrocast_target_data,
            sample_rows=flu_metrocast_raw_df.loc[flu_metrocast_raw_df['output_type'] == 'sample'],
        )
        add_model_info(flu_metrocast_processor_object, args.flu_metrocast_hub_path)
        # Iteratively save output files
        logger.info("Saving flu metrocast JSON files...")
        for filename, contents in flu_metrocast_processor_object.output_dict.items():
            save_json_file(
                pathogen='flumetrocast',
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True,
            )
        save_evaluation("flumetrocast", flu_metrocast_hub_conn, flu_metrocast_target_data, args.output_path)
        logger.info("Fetching documents for Forecast Checker...")
        forecastchecker_fetch(hub_path=args.flu_metrocast_hub_path, folder_name="flumetrocast", output_path=args.output_path)
        logger.info("Success ✅")
        del flu_metrocast_hub_conn, flu_metrocast_raw_df, flu_metrocast_hubverse_df, flu_metrocast_target_data, flu_metrocast_processor_object, contents

    if args.NHSN:
        NHSN_processor_object = NHSNDataProcessor(resource_id='ua7e-t2fy', preliminary_resource_id='mpgq-jmmr', replace_column_names=True)
        logger.info("Iteratively saving NHSN JSON files...")
        for filename, contents in NHSN_processor_object.output_dict.items():
            save_json_file(
                pathogen="nhsn",
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True
            )
        logger.info("Success ✅")

    if args.NSSP:
        NSSP_processor_object = NSSPDataProcessor(resource_id='rdmq-nq56')
        logger.info("Iteratively saving NSSP JSON files...")
        for filename, contents in NSSP_processor_object.output_dict.items():
            save_json_file(
                pathogen="nssp",
                output_path=args.output_path,
                output_filename=filename,
                file_contents=contents,
                overwrite=True
            )
        logger.info("Success ✅")
        # save the location info we need to save (for easier frontend processing w/ schematic map of states)
        save_json_file(
            pathogen="nssp",
            output_path=args.output_path,
            output_filename="location_info.json",
            file_contents = NSSP_processor_object.output_dict["location_info.json"],
            overwrite=True
        )
    
    logger.info("Process complete.")


if __name__ == "__main__":
    main()
    
