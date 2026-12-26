import java.util.Arrays;

public class FancifulNumber {

    public static void main(String[] args) {
        int N = Integer.parseInt(args[0]);

        int[] perm1 = new int[N];
        int[] count = new int[N];
        int r = N;
        int permCount = 0;
        int maxFlips = 0;
        int checksum = 0;

        for (int i = 0; i < N; i++) {
            perm1[i] = i;
        }

        while (true) {
            while (r != 1) {
                count[r - 1] = r;
                r--;
            }

            int[] perm = Arrays.copyOf(perm1, N);
            int flips = 0;

            if (perm[0] != 0) {
                while (perm[0] != 0) {
                    int k = perm[0];
                    reverse(perm, 0, k);
                    flips++;
                }
            }

            maxFlips = Math.max(maxFlips, flips);

            if (permCount % 2 == 0) {
                checksum += flips;
            } else {
                checksum -= flips;
            }

            int i = 0;
            while (true) {
                if (r == N) {
                    System.out.println(checksum);
                    System.out.println("Pfannkuchen(" + N + ") = " + maxFlips);
                    return;
                }

                int perm0 = perm1[0];
                for (i = 0; i < r; i++) {
                    perm1[i] = perm1[i + 1];
                }
                perm1[r] = perm0;
                count[r]--;

                if (count[r] > 0) {
                    break;
                }
                r++;
            }

            permCount++;
        }
    }

    private static void reverse(int[] arr, int start, int end) {
        while (start < end) {
            int temp = arr[start];
            arr[start] = arr[end];
            arr[end] = temp;
            start++;
            end--;
        }
    }
}
