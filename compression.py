import array

class StandardPostings:
    """ 
    Class dengan static methods, untuk mengubah representasi postings list
    yang awalnya adalah List of integer, berubah menjadi sequence of bytes.
    Kita menggunakan Library array di Python.

    ASUMSI: postings_list untuk sebuah term MUAT di memori!

    Silakan pelajari:
        https://docs.python.org/3/library/array.html
    """

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list menjadi stream of bytes

        Parameters
        ----------
        postings_list: List[int]
            List of docIDs (postings)

        Returns
        -------
        bytes
            bytearray yang merepresentasikan urutan integer di postings_list
        """
        # Untuk yang standard, gunakan L untuk unsigned long, karena docID
        # tidak akan negatif. Dan kita asumsikan docID yang paling besar
        # cukup ditampung di representasi 4 byte unsigned.
        return array.array('L', postings_list).tobytes()

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decodes postings_list dari sebuah stream of bytes

        Parameters
        ----------
        encoded_postings_list: bytes
            bytearray merepresentasikan encoded postings list sebagai keluaran
            dari static method encode di atas.

        Returns
        -------
        List[int]
            list of docIDs yang merupakan hasil decoding dari encoded_postings_list
        """
        decoded_postings_list = array.array('L')
        decoded_postings_list.frombytes(encoded_postings_list)
        return decoded_postings_list.tolist()

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies menjadi stream of bytes

        Parameters
        ----------
        tf_list: List[int]
            List of term frequencies

        Returns
        -------
        bytes
            bytearray yang merepresentasikan nilai raw TF kemunculan term di setiap
            dokumen pada list of postings
        """
        return StandardPostings.encode(tf_list)

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decodes list of term frequencies dari sebuah stream of bytes

        Parameters
        ----------
        encoded_tf_list: bytes
            bytearray merepresentasikan encoded term frequencies list sebagai keluaran
            dari static method encode_tf di atas.

        Returns
        -------
        List[int]
            List of term frequencies yang merupakan hasil decoding dari encoded_tf_list
        """
        return StandardPostings.decode(encoded_tf_list)

class VBEPostings:
    """ 
    Berbeda dengan StandardPostings, dimana untuk suatu postings list,
    yang disimpan di disk adalah sequence of integers asli dari postings
    list tersebut apa adanya.

    Pada VBEPostings, kali ini, yang disimpan adalah gap-nya, kecuali
    posting yang pertama. Barulah setelah itu di-encode dengan Variable-Byte
    Enconding algorithm ke bytestream.

    Contoh:
    postings list [34, 67, 89, 454] akan diubah dulu menjadi gap-based,
    yaitu [34, 33, 22, 365]. Barulah setelah itu di-encode dengan algoritma
    compression Variable-Byte Encoding, dan kemudian diubah ke bytesream.

    ASUMSI: postings_list untuk sebuah term MUAT di memori!

    """

    @staticmethod
    def vb_encode_number(number):
        """
        Encodes a number using Variable-Byte Encoding
        Lihat buku teks kita!
        """
        bytes = []
        while True:
            bytes.insert(0, number % 128) # prepend ke depan
            if number < 128:
                break
            number = number // 128
        bytes[-1] += 128 # bit awal pada byte terakhir diganti 1
        return array.array('B', bytes).tobytes()

    @staticmethod
    def vb_encode(list_of_numbers):
        """ 
        Melakukan encoding (tentunya dengan compression) terhadap
        list of numbers, dengan Variable-Byte Encoding
        """
        bytes = []
        for number in list_of_numbers:
            bytes.append(VBEPostings.vb_encode_number(number))
        return b"".join(bytes)

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list menjadi stream of bytes (dengan Variable-Byte
        Encoding). JANGAN LUPA diubah dulu ke gap-based list, sebelum
        di-encode dan diubah ke bytearray.

        Parameters
        ----------
        postings_list: List[int]
            List of docIDs (postings)

        Returns
        -------
        bytes
            bytearray yang merepresentasikan urutan integer di postings_list
        """
        gap_postings_list = [postings_list[0]]
        for i in range(1, len(postings_list)):
            gap_postings_list.append(postings_list[i] - postings_list[i-1])
        return VBEPostings.vb_encode(gap_postings_list)

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies menjadi stream of bytes

        Parameters
        ----------
        tf_list: List[int]
            List of term frequencies

        Returns
        -------
        bytes
            bytearray yang merepresentasikan nilai raw TF kemunculan term di setiap
            dokumen pada list of postings
        """
        return VBEPostings.vb_encode(tf_list)

    @staticmethod
    def vb_decode(encoded_bytestream):
        """
        Decoding sebuah bytestream yang sebelumnya di-encode dengan
        variable-byte encoding.
        """
        n = 0
        numbers = []
        decoded_bytestream = array.array('B')
        decoded_bytestream.frombytes(encoded_bytestream)
        bytestream = decoded_bytestream.tolist()
        for byte in bytestream:
            if byte < 128:
                n = 128 * n + byte
            else:
                n = 128 * n + (byte - 128)
                numbers.append(n)
                n = 0
        return numbers

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decodes postings_list dari sebuah stream of bytes. JANGAN LUPA
        bytestream yang di-decode dari encoded_postings_list masih berupa
        gap-based list.

        Parameters
        ----------
        encoded_postings_list: bytes
            bytearray merepresentasikan encoded postings list sebagai keluaran
            dari static method encode di atas.

        Returns
        -------
        List[int]
            list of docIDs yang merupakan hasil decoding dari encoded_postings_list
        """
        decoded_postings_list = VBEPostings.vb_decode(encoded_postings_list)
        total = decoded_postings_list[0]
        ori_postings_list = [total]
        for i in range(1, len(decoded_postings_list)):
            total += decoded_postings_list[i]
            ori_postings_list.append(total)
        return ori_postings_list

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decodes list of term frequencies dari sebuah stream of bytes

        Parameters
        ----------
        encoded_tf_list: bytes
            bytearray merepresentasikan encoded term frequencies list sebagai keluaran
            dari static method encode_tf di atas.

        Returns
        -------
        List[int]
            List of term frequencies yang merupakan hasil decoding dari encoded_tf_list
        """
        return VBEPostings.vb_decode(encoded_tf_list)

class EGPostings:
    """
    Bit-level compression using Elias-Gamma Encoding.

    For docIDs: gaps are computed first (like VBEPostings), then each gap is
    encoded with Elias-Gamma. For TFs: values are encoded directly (no gap).

    Elias-Gamma encodes a positive integer n as:
        - floor(log2(n)) zero bits  (unary length prefix)
        - 1 bit                     (separator)
        - n - 2^floor(log2(n)) in binary using floor(log2(n)) bits  (remainder)

    Examples: 1->"1", 2->"010", 3->"011", 4->"00100", 7->"00111"

    A 4-byte big-endian count is prepended to each encoded stream so the
    decoder knows how many integers to expect (trailing zero-padding bits
    would otherwise be ambiguous).

    ASUMSI: postings_list untuk sebuah term MUAT di memori!
    """

    @staticmethod
    def _encode_number(n, bits):
        """Append Elias-Gamma encoding of n >= 1 to bits list."""
        k = n.bit_length() - 1          # floor(log2(n))
        bits.extend([0] * k)            # k zero-bits (unary prefix)
        bits.append(1)                  # separator bit
        for shift in range(k - 1, -1, -1):
            bits.append((n >> shift) & 1)

    @staticmethod
    def _bits_to_bytes(bits):
        """Pack list of bits (0/1 ints) into bytes, zero-padding the final byte."""
        remainder = len(bits) % 8
        if remainder:
            bits = bits + [0] * (8 - remainder)
        result = bytearray()
        for i in range(0, len(bits), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | bits[i + j]
            result.append(byte)
        return bytes(result)

    @staticmethod
    def _bytes_to_bits(data):
        """Unpack bytes into a list of bits (MSB first)."""
        bits = []
        for byte in data:
            for shift in range(7, -1, -1):
                bits.append((byte >> shift) & 1)
        return bits

    @staticmethod
    def _decode_number(bits, pos):
        """Decode one Elias-Gamma number starting at pos. Returns (value, new_pos)."""
        k = 0
        while pos < len(bits) and bits[pos] == 0:
            k += 1
            pos += 1
        pos += 1        # skip separator '1' bit
        value = 1
        for _ in range(k):
            value = (value << 1) | bits[pos]
            pos += 1
        return value, pos

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list menjadi stream of bytes dengan Elias-Gamma Encoding.
        Diubah dulu ke gap-based list sebelum di-encode.

        Parameters
        ----------
        postings_list: List[int]
            List of docIDs (postings)

        Returns
        -------
        bytes
            4-byte count prefix + Elias-Gamma encoded bit stream packed into bytes
        """
        gaps = [postings_list[0]]
        for i in range(1, len(postings_list)):
            gaps.append(postings_list[i] - postings_list[i - 1])
        bits = []
        for g in gaps:
            EGPostings._encode_number(g, bits)
        count_bytes = len(postings_list).to_bytes(4, 'big')
        return count_bytes + EGPostings._bits_to_bytes(bits)

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decodes postings_list dari stream of bytes (Elias-Gamma).
        Hasil decode masih gap-based, perlu direkonstruksi ke absolute docIDs.

        Parameters
        ----------
        encoded_postings_list: bytes

        Returns
        -------
        List[int]
            list of docIDs
        """
        count = int.from_bytes(encoded_postings_list[:4], 'big')
        bits = EGPostings._bytes_to_bits(encoded_postings_list[4:])
        gaps = []
        pos = 0
        for _ in range(count):
            val, pos = EGPostings._decode_number(bits, pos)
            gaps.append(val)
        result = [gaps[0]]
        for i in range(1, len(gaps)):
            result.append(result[-1] + gaps[i])
        return result

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies dengan Elias-Gamma Encoding.
        TF di-encode langsung tanpa gap (TF >= 1 selalu valid untuk Elias-Gamma).

        Parameters
        ----------
        tf_list: List[int]

        Returns
        -------
        bytes
        """
        bits = []
        for tf in tf_list:
            EGPostings._encode_number(tf, bits)
        count_bytes = len(tf_list).to_bytes(4, 'big')
        return count_bytes + EGPostings._bits_to_bytes(bits)

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decodes list of term frequencies dari stream of bytes (Elias-Gamma).

        Parameters
        ----------
        encoded_tf_list: bytes

        Returns
        -------
        List[int]
        """
        count = int.from_bytes(encoded_tf_list[:4], 'big')
        bits = EGPostings._bytes_to_bits(encoded_tf_list[4:])
        result = []
        pos = 0
        for _ in range(count):
            val, pos = EGPostings._decode_number(bits, pos)
            result.append(val)
        return result


if __name__ == '__main__':

    postings_list = [34, 67, 89, 454, 2345738]
    tf_list = [12, 10, 3, 4, 1]
    for Postings in [StandardPostings, VBEPostings, EGPostings]:
        print(Postings.__name__)
        encoded_postings_list = Postings.encode(postings_list)
        encoded_tf_list = Postings.encode_tf(tf_list)
        print("byte hasil encode postings: ", encoded_postings_list)
        print("ukuran encoded postings   : ", len(encoded_postings_list), "bytes")
        print("byte hasil encode TF list : ", encoded_tf_list)
        print("ukuran encoded postings   : ", len(encoded_tf_list), "bytes")
        
        decoded_posting_list = Postings.decode(encoded_postings_list)
        decoded_tf_list = Postings.decode_tf(encoded_tf_list)
        print("hasil decoding (postings): ", decoded_posting_list)
        print("hasil decoding (TF list) : ", decoded_tf_list)
        assert decoded_posting_list == postings_list, "hasil decoding tidak sama dengan postings original"
        assert decoded_tf_list == tf_list, "hasil decoding tidak sama dengan postings original"
        print()
