"""Tests for dataset validation."""

import pytest

from classy_bench.exceptions import DatasetValidationError
from classy_bench.utils.validation import validate_dataset


def create_csv_file(path, content):
    """Helper to create CSV file."""
    path.write_text(content)


class TestValidateDataset:
    """Tests for validate_dataset function."""

    def test_valid_dataset(self, tmp_path):
        """Test validation passes for valid dataset."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, valid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path))

    def test_missing_train_file(self, tmp_path):
        """Test validation fails when train.csv is missing."""
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required file: train\.csv"):
            validate_dataset(str(tmp_path))

    def test_missing_dev_file(self, tmp_path):
        """Test validation fails when dev.csv is missing."""
        train_csv = tmp_path / "train.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required file: dev\.csv"):
            validate_dataset(str(tmp_path))

    def test_missing_test_file(self, tmp_path):
        """Test validation fails when test.csv is missing."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, valid_content)
        create_csv_file(dev_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required file: test\.csv"):
            validate_dataset(str(tmp_path))

    def test_missing_id_column(self, tmp_path):
        """Test validation fails when id column is missing."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'text,labels\n"Sample text","[Label1, Label2]"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required columns.*id"):
            validate_dataset(str(tmp_path))

    def test_missing_text_column(self, tmp_path):
        """Test validation fails when text column is missing."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'id,labels\n1,"[Label1, Label2]"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required columns.*text"):
            validate_dataset(str(tmp_path))

    def test_missing_labels_column(self, tmp_path):
        """Test validation fails when labels column is missing."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'id,text\n1,"Sample text"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match=r"Missing required columns.*labels"):
            validate_dataset(str(tmp_path))

    def test_empty_file_no_data_rows(self, tmp_path):
        """Test validation fails when file has no data rows."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        empty_content = "id,text,labels\n"
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, empty_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match="File has no data rows"):
            validate_dataset(str(tmp_path))

    def test_invalid_labels_format(self, tmp_path):
        """Test validation fails when labels cannot be parsed."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'id,text,labels\n1,"Sample text","Label1, Label2"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match="Cannot parse labels"):
            validate_dataset(str(tmp_path))

    def test_labels_with_syntax_error(self, tmp_path):
        """Test validation fails when labels have syntax errors."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError, match="Cannot parse labels"):
            validate_dataset(str(tmp_path))

    def test_duplicate_ids_warning(self, tmp_path, caplog):
        """Test validation logs warning for duplicate IDs."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        duplicate_content = 'id,text,labels\n1,"Sample text 1","[Label1]"\n1,"Sample text 2","[Label2]"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, duplicate_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path))

        assert "Duplicate id" in caplog.text

    def test_empty_text_warning(self, tmp_path, caplog):
        """Test validation logs warning for empty text."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        empty_text_content = 'id,text,labels\n1,"","[Label1]"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, empty_text_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path))

        assert "Empty text field" in caplog.text

    def test_labels_with_whitespace_warning(self, tmp_path, caplog):
        """Test validation logs warning for labels with suspicious whitespace."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        whitespace_content = 'id,text,labels\n1,"Sample text","[Label1 , Label2]"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, whitespace_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path))

        assert "whitespace" in caplog.text.lower()

    def test_strict_mode_scans_all_rows(self, tmp_path):
        """Test strict mode scans all rows instead of sampling."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, valid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path), strict=True)

    def test_custom_sample_rows(self, tmp_path):
        """Test custom sample_rows_per_file parameter."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, valid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path), sample_rows_per_file=100)

    def test_multiple_errors_collected(self, tmp_path):
        """Test that multiple errors are collected and reported."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_content = 'id,text,labels\n1,"Sample text","invalid"\n2,"Sample text 2","also invalid"\n'
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError) as exc_info:
            validate_dataset(str(tmp_path))

        assert "Cannot parse labels" in str(exc_info.value)

    def test_valid_dataset_with_various_label_formats(self, tmp_path):
        """Test validation passes for various valid label formats."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        valid_content = """id,text,labels
1,"Sample text 1","[Label1, Label2]"
2,"Sample text 2","[SingleLabel]"
3,"Sample text 3","[]"
4,"Sample text 4","[Label With Spaces, AnotherLabel]"
"""

        create_csv_file(train_csv, valid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        validate_dataset(str(tmp_path))

    def test_error_limit_per_file(self, tmp_path):
        """Test that error collection stops at MAX_ERRORS_PER_FILE."""
        train_csv = tmp_path / "train.csv"
        dev_csv = tmp_path / "dev.csv"
        test_csv = tmp_path / "test.csv"

        invalid_rows = ["id,text,labels\n"]
        for i in range(100):
            invalid_rows.append(f'{i},"Sample text","invalid"\n')

        invalid_content = "".join(invalid_rows)
        valid_content = 'id,text,labels\n1,"Sample text","[Label1, Label2]"\n'

        create_csv_file(train_csv, invalid_content)
        create_csv_file(dev_csv, valid_content)
        create_csv_file(test_csv, valid_content)

        with pytest.raises(DatasetValidationError) as exc_info:
            validate_dataset(str(tmp_path))

        error_msg = str(exc_info.value)
        assert "Cannot parse labels" in error_msg
        assert "more errors" in error_msg or len(error_msg.split("\n")) <= 25


@pytest.mark.s3
class TestValidateDatasetS3:
    """Tests for S3 dataset validation."""

    def test_s3_path_validation(self):
        """Test validation with S3 path (requires AWS credentials)."""
        pytest.skip("S3 integration test - requires AWS credentials and test data")
