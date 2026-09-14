import sys

import train


if __name__ == '__main__':
    if '--preset' not in sys.argv:
        sys.argv.insert(1, '--preset')
        sys.argv.insert(2, 'S')
    train.main()
